"""scan_v008: N-inner loop with 1D associative_scan per state.

Experiment e008 — Ideas queue #1 (CUDA-style mapping).
Hypothesis: Restructure scan to loop over N inside each L-chunk, doing a [BLOCK_L]
  1D scan per state instead of one [BLOCK_N, BLOCK_L] 2D scan. Load u/delta/z once
  per chunk, shared across all N iterations. 1D scan state uses far fewer registers
  than 2D, enabling larger BLOCK_L (128-512). More sequential work per thread with
  larger BLOCK_L, closer to CUDA's approach of sequential scan in registers.

Parent: scan_v007.py (e007)
Expected: registers 88->60-75, instructions down, 5-15% speedup over v007.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _scan_combine_1d(a_left, b_left, a_right, b_right):
    """Combine for linear recurrence h[t] = a[t]*h[t-1] + b[t]."""
    return a_left * a_right, a_right * b_left + b_right


def _configs():
    configs = []
    for block_l in [64, 128, 256, 512]:
        configs.append(triton.Config({'BLOCK_L': block_l}, num_warps=1, num_stages=1))
    return configs


@triton.autotune(configs=_configs(), key=['batch', 'dim', 'seqlen', 'dstate'])
@triton.jit
def _selective_scan_fwd_v008(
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

    # State indices for carry management
    n_idx = tl.arange(0, BLOCK_N)  # [BLOCK_N]

    # Load per-channel constants
    D_val = tl.load(D_ptr + d).to(tl.float32)
    dbias = tl.load(delta_bias_ptr + d).to(tl.float32)

    # Carry state h[BLOCK_N] in FP32
    h_carry = tl.zeros([BLOCK_N], dtype=tl.float32)

    # Base pointers for this (b, d)
    u_base = u_ptr + b * stride_u_b + d * stride_u_d
    delta_base = delta_ptr + b * stride_delta_b + d * stride_delta_d
    z_base = z_ptr + b * stride_z_b + d * stride_z_d
    out_base = out_ptr + b * stride_out_b + d * stride_out_d
    B_base = B_ptr + b * stride_B_b
    C_base = C_ptr + b * stride_C_b
    A_base = A_ptr + d * stride_A_d

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453

    # Precompute L-offset block and pointer templates
    l_offs = tl.arange(0, BLOCK_L)  # [BLOCK_L]
    u_ptrs = u_base + l_offs * stride_u_l
    delta_ptrs = delta_base + l_offs * stride_delta_l
    z_ptrs = z_base + l_offs * stride_z_l
    out_ptrs = out_base + l_offs * stride_out_l

    # Strides to advance pointer blocks by one BLOCK_L chunk
    u_adv = BLOCK_L * stride_u_l
    delta_adv = BLOCK_L * stride_delta_l
    z_adv = BLOCK_L * stride_z_l
    out_adv = BLOCK_L * stride_out_l
    B_adv = BLOCK_L * stride_B_l
    C_adv = BLOCK_L * stride_C_l

    # Carry extraction: last element mask [BLOCK_L]
    last_mask = (l_offs == (BLOCK_L - 1)).to(tl.float32)

    num_full_chunks = seqlen // BLOCK_L

    # === Main loop: full chunks ===
    for _chunk in range(num_full_chunks):
        # Load u, delta, z once per chunk [BLOCK_L] — shared across all N
        u_chunk = tl.load(u_ptrs).to(tl.float32)
        delta_chunk = tl.load(delta_ptrs).to(tl.float32)
        z_chunk = tl.load(z_ptrs).to(tl.float32)

        # Softplus(delta + bias)
        delta_chunk = delta_chunk + dbias
        delta_chunk = tl.where(
            delta_chunk <= 20.0,
            tl.math.log2(1.0 + tl.math.exp2(delta_chunk * LOG2E)) * LN2,
            delta_chunk,
        )

        # Accumulator for y[BLOCK_L]
        y_acc = tl.zeros([BLOCK_L], dtype=tl.float32)

        # B/C base pointers for this chunk
        B_chunk_base = B_base + (_chunk * BLOCK_L) * stride_B_l
        C_chunk_base = C_base + (_chunk * BLOCK_L) * stride_C_l

        # === N-inner loop: 1D scan per state ===
        for n in range(dstate):
            # Load A[d, n] scalar
            A_val = tl.load(A_base + n * stride_A_n).to(tl.float32)

            # Load B[b, n, chunk] and C[b, n, chunk] — [BLOCK_L] contiguous
            B_1d = tl.load(B_chunk_base + n * stride_B_n + l_offs * stride_B_l).to(tl.float32)
            C_1d = tl.load(C_chunk_base + n * stride_C_n + l_offs * stride_C_l).to(tl.float32)

            # deltaA[l] = exp(A_val * delta[l])  — [BLOCK_L]
            deltaA_1d = tl.math.exp2(A_val * delta_chunk * LOG2E)
            # deltaBu[l] = delta[l] * B[l] * u[l]  — [BLOCK_L]
            deltaBu_1d = delta_chunk * B_1d * u_chunk

            # 1D associative scan over L
            prefix_a, prefix_b = tl.associative_scan(
                (deltaA_1d, deltaBu_1d), axis=0, combine_fn=_scan_combine_1d
            )

            # Extract carry for state n from h_carry[BLOCK_N]
            carry_sel = (n_idx == n).to(tl.float32)  # [BLOCK_N] one-hot
            h_n = tl.sum(h_carry * carry_sel)  # scalar

            # Apply carry from previous chunk
            h_1d = prefix_a * h_n + prefix_b  # [BLOCK_L]

            # New carry = last element of h_1d
            new_carry = tl.sum(h_1d * last_mask)  # scalar

            # Update h_carry[n]
            h_carry = tl.where(n_idx == n, new_carry, h_carry)

            # Accumulate output: y += C[n,l] * h[n,l]
            y_acc += C_1d * h_1d

        # D skip + z gate
        y_acc = y_acc + D_val * u_chunk
        out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)

        # Store
        tl.store(out_ptrs, out_chunk.to(tl.bfloat16))

        # Advance pointers
        u_ptrs += u_adv
        delta_ptrs += delta_adv
        z_ptrs += z_adv
        out_ptrs += out_adv

    # === Remainder chunk (if seqlen % BLOCK_L != 0) ===
    remainder = seqlen - num_full_chunks * BLOCK_L
    if remainder > 0:
        l_mask = l_offs < remainder

        u_chunk = tl.load(u_ptrs, mask=l_mask, other=0.0).to(tl.float32)
        delta_chunk = tl.load(delta_ptrs, mask=l_mask, other=0.0).to(tl.float32)
        z_chunk = tl.load(z_ptrs, mask=l_mask, other=0.0).to(tl.float32)

        delta_chunk = delta_chunk + dbias
        delta_chunk = tl.where(
            delta_chunk <= 20.0,
            tl.math.log2(1.0 + tl.math.exp2(delta_chunk * LOG2E)) * LN2,
            delta_chunk,
        )

        y_acc = tl.zeros([BLOCK_L], dtype=tl.float32)

        B_chunk_base = B_base + (num_full_chunks * BLOCK_L) * stride_B_l
        C_chunk_base = C_base + (num_full_chunks * BLOCK_L) * stride_C_l

        for n in range(dstate):
            A_val = tl.load(A_base + n * stride_A_n).to(tl.float32)
            B_1d = tl.load(B_chunk_base + n * stride_B_n + l_offs * stride_B_l, mask=l_mask, other=0.0).to(tl.float32)
            C_1d = tl.load(C_chunk_base + n * stride_C_n + l_offs * stride_C_l, mask=l_mask, other=0.0).to(tl.float32)

            deltaA_1d = tl.math.exp2(A_val * delta_chunk * LOG2E)
            deltaBu_1d = delta_chunk * B_1d * u_chunk

            # Pad invalid positions to identity for scan
            deltaA_1d = tl.where(l_mask, deltaA_1d, 1.0)
            deltaBu_1d = tl.where(l_mask, deltaBu_1d, 0.0)

            prefix_a, prefix_b = tl.associative_scan(
                (deltaA_1d, deltaBu_1d), axis=0, combine_fn=_scan_combine_1d
            )

            carry_sel = (n_idx == n).to(tl.float32)
            h_n = tl.sum(h_carry * carry_sel)
            h_1d = prefix_a * h_n + prefix_b
            new_carry = tl.sum(h_1d * last_mask)
            h_carry = tl.where(n_idx == n, new_carry, h_carry)

            y_acc += C_1d * h_1d

        y_acc = y_acc + D_val * u_chunk
        out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
        tl.store(out_ptrs, out_chunk.to(tl.bfloat16), mask=l_mask)


def selective_scan_fn(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Triton selective scan forward with N-inner 1D scan structure.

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

    u = u.contiguous()
    delta = delta.contiguous()
    A = A.contiguous()
    B_mat = B_mat.contiguous()
    C = C.contiguous()
    z = z.contiguous()

    out = torch.empty_like(u)

    BLOCK_N = triton.next_power_of_2(dstate)

    grid = (batch * dim,)
    _selective_scan_fwd_v008[grid](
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
