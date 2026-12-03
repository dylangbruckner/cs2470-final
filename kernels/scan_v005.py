"""scan_v005: Autotune num_warps on chunked parallel scan.

Experiment e005 — raise occupancy above 33%.
Hypothesis: e004 occupancy limited to 33% by 16 blocks/SM cap (1 warp/block
  on sm_86). Autotune num_warps in {1,2,4} alongside BLOCK_L. With 2
  warps/block: 16 blocks -> 32 warps -> 66% occupancy. v004 has [BLOCK_N,
  BLOCK_L] 2D work per block, enough to keep multiple warps busy.

Parent: scan_v004.py (e004)
Expected: 1.1-1.5x over e004 from higher occupancy.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _scan_combine(a_left, b_left, a_right, b_right):
    """Combine function for linear recurrence h[t] = a[t]*h[t-1] + b[t].

    (a_l, b_l) o (a_r, b_r) = (a_l * a_r, a_r * b_l + b_r)
    """
    return a_left * a_right, a_right * b_left + b_right


def _configs():
    configs = []
    for block_l in [16, 32, 64, 128]:
        for nw in [1, 2, 4]:
            configs.append(triton.Config({'BLOCK_L': block_l}, num_warps=nw, num_stages=1))
    return configs


@triton.autotune(configs=_configs(), key=['batch', 'dim', 'seqlen', 'dstate'])
@triton.jit
def _selective_scan_fwd_v005(
    # Pointers
    u_ptr, delta_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, delta_bias_ptr, out_ptr,
    # Dimensions
    batch, dim, seqlen, dstate,
    # Strides for u, delta, z, out: (B, D, L)
    stride_u_b, stride_u_d, stride_u_l,
    stride_delta_b, stride_delta_d, stride_delta_l,
    stride_z_b, stride_z_d, stride_z_l,
    stride_out_b, stride_out_d, stride_out_l,
    # Strides for B, C: (B, N, L)
    stride_B_b, stride_B_n, stride_B_l,
    stride_C_b, stride_C_n, stride_C_l,
    # Strides for A: (D, N)
    stride_A_d, stride_A_n,
    # Constexpr block sizes
    BLOCK_N: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    # One program per (batch, d_channel) — BLOCK_D=1
    pid = tl.program_id(0)
    b = pid // dim
    d = pid % dim

    # State indices
    n_idx = tl.arange(0, BLOCK_N)  # [BLOCK_N]
    n_mask = n_idx < dstate

    # Load per-channel constants
    D_val = tl.load(D_ptr + d).to(tl.float32)
    dbias = tl.load(delta_bias_ptr + d).to(tl.float32)

    # Load A[d, :] — [BLOCK_N]
    A_n = tl.load(
        A_ptr + d * stride_A_d + n_idx * stride_A_n,
        mask=n_mask, other=0.0
    ).to(tl.float32)

    # Carry state h[BLOCK_N] in FP32
    h_carry = tl.zeros([BLOCK_N], dtype=tl.float32)

    # Base pointers for this (b, d)
    u_base = u_ptr + b * stride_u_b + d * stride_u_d
    delta_base = delta_ptr + b * stride_delta_b + d * stride_delta_d
    z_base = z_ptr + b * stride_z_b + d * stride_z_d
    out_base = out_ptr + b * stride_out_b + d * stride_out_d
    B_base = B_ptr + b * stride_B_b
    C_base = C_ptr + b * stride_C_b

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453

    # Chunk over L
    for l_start in range(0, seqlen, BLOCK_L):
        l_idx = l_start + tl.arange(0, BLOCK_L)  # [BLOCK_L]
        l_mask = l_idx < seqlen

        # === Coalesced loads: contiguous along L (fastest-varying dim) ===

        # u[d, l_start:l_start+BLOCK_L] — [BLOCK_L], contiguous
        u_chunk = tl.load(
            u_base + l_idx * stride_u_l,
            mask=l_mask, other=0.0
        ).to(tl.float32)

        # delta[d, l_start:l_start+BLOCK_L] — [BLOCK_L], contiguous
        delta_chunk = tl.load(
            delta_base + l_idx * stride_delta_l,
            mask=l_mask, other=0.0
        ).to(tl.float32)

        # z[d, l_start:l_start+BLOCK_L] — [BLOCK_L], contiguous
        z_chunk = tl.load(
            z_base + l_idx * stride_z_l,
            mask=l_mask, other=0.0
        ).to(tl.float32)

        # B[b, :, l_start:l_start+BLOCK_L] — [BLOCK_N, BLOCK_L]
        # Each row (fixed n) is contiguous along L → coalesced
        B_chunk = tl.load(
            B_base + n_idx[:, None] * stride_B_n + l_idx[None, :] * stride_B_l,
            mask=n_mask[:, None] & l_mask[None, :], other=0.0
        ).to(tl.float32)

        # C[b, :, l_start:l_start+BLOCK_L] — [BLOCK_N, BLOCK_L]
        C_chunk = tl.load(
            C_base + n_idx[:, None] * stride_C_n + l_idx[None, :] * stride_C_l,
            mask=n_mask[:, None] & l_mask[None, :], other=0.0
        ).to(tl.float32)

        # === Softplus(delta + bias) ===
        delta_chunk = delta_chunk + dbias
        delta_chunk = tl.where(
            delta_chunk <= 20.0,
            tl.math.log2(1.0 + tl.math.exp2(delta_chunk * LOG2E)) * LN2,
            delta_chunk,
        )

        # === Compute deltaA and deltaBu for all (n, l) in chunk ===
        # deltaA[n, l] = exp(A[n] * delta[l])  — [BLOCK_N, BLOCK_L]
        deltaA = tl.math.exp2(A_n[:, None] * delta_chunk[None, :] * LOG2E)
        # deltaBu[n, l] = delta[l] * B[n, l] * u[l]  — [BLOCK_N, BLOCK_L]
        deltaBu = delta_chunk[None, :] * B_chunk * u_chunk[None, :]

        # Mask padding positions to identity (deltaA=1, deltaBu=0)
        # so the scan ignores them
        deltaA = tl.where(l_mask[None, :], deltaA, 1.0)
        deltaBu = tl.where(l_mask[None, :], deltaBu, 0.0)

        # === Parallel prefix scan over L within chunk ===
        # For recurrence h[t] = deltaA[t] * h[t-1] + deltaBu[t]
        # scan returns prefix compositions: (prefix_a, prefix_b)
        # where h[t] = prefix_a[t] * h_initial + prefix_b[t]
        prefix_a, prefix_b = tl.associative_scan(
            (deltaA, deltaBu), axis=1, combine_fn=_scan_combine
        )

        # === Apply carry from previous chunk ===
        # h_all[n, l] = prefix_a[n, l] * h_carry[n] + prefix_b[n, l]
        h_all = prefix_a * h_carry[:, None] + prefix_b

        # === Update carry for next chunk ===
        # h_carry = h_all[:, BLOCK_L-1] (last valid position in chunk)
        # Extract last column using mask + sum
        last_mask = (tl.arange(0, BLOCK_L) == (BLOCK_L - 1)).to(tl.float32)
        h_carry = tl.sum(h_all * last_mask[None, :], axis=1)

        # === Compute output ===
        # y[l] = sum_n(C[n, l] * h[n, l]) — [BLOCK_L]
        y = tl.sum(C_chunk * h_all, axis=0)

        # D skip connection
        y = y + D_val * u_chunk

        # z gate: out = y * silu(z) = y * z * sigmoid(z)
        out_chunk = y * z_chunk * tl.sigmoid(z_chunk)

        # === Coalesced store: contiguous along L ===
        tl.store(
            out_base + l_idx * stride_out_l,
            out_chunk.to(tl.bfloat16),
            mask=l_mask,
        )


def selective_scan_fn(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Triton selective scan forward with chunked L parallel scan.

    Args:
        u: (B, D, L) bf16
        delta: (B, D, L) bf16
        A: (D, N) fp32
        B_mat: (B, N, L) bf16
        C: (B, N, L) bf16
        D_vec: (D,) fp32
        z: (B, D, L) bf16
        delta_bias: (D,) fp32

    Returns:
        out: (B, D, L) bf16
    """
    batch, dim, seqlen = u.shape
    dstate = A.shape[1]

    # Ensure contiguous
    u = u.contiguous()
    delta = delta.contiguous()
    A = A.contiguous()
    B_mat = B_mat.contiguous()
    C = C.contiguous()
    z = z.contiguous()

    out = torch.empty_like(u)

    # BLOCK_N must be a power of 2 >= dstate
    BLOCK_N = triton.next_power_of_2(dstate)

    # Grid: one program per (batch, d_channel)
    grid = (batch * dim,)
    _selective_scan_fwd_v005[grid](
        u, delta, A, B_mat, C, D_vec, z, delta_bias, out,
        batch, dim, seqlen, dstate,
        u.stride(0), u.stride(1), u.stride(2),
        delta.stride(0), delta.stride(1), delta.stride(2),
        z.stride(0), z.stride(1), z.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        B_mat.stride(0), B_mat.stride(1), B_mat.stride(2),
        C.stride(0), C.stride(1), C.stride(2),
        A.stride(0), A.stride(1),
        BLOCK_N=BLOCK_N,
    )

    return out
