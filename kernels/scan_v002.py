"""scan_v002: Restructured Triton selective-scan with BLOCK_D tiling.

Experiment e002 — Ideas queue #1 (restructure to tile D).
Hypothesis: Tile D dimension so each program handles BLOCK_D channels.
  B and C (shape [N, L]) are shared across the BLOCK_D channels,
  reducing global memory reads by ~2-3x.
  State h[BLOCK_D, BLOCK_N] kept in FP32 registers.
  Sequential scan over L (unchanged from v000).
  Autotune BLOCK_D across {1, 2, 4, 8, 16}.

Parent: scan_v000.py (e000)
Expected: 1.5-3x speedup over v000 from reduced memory traffic (B/C sharing).
"""

import torch
import triton
import triton.language as tl


def _configs():
    configs = []
    for block_d in [1, 2, 4, 8, 16]:
        configs.append(triton.Config({'BLOCK_D': block_d}, num_warps=1, num_stages=1))
    return configs


@triton.autotune(configs=_configs(), key=['dim', 'seqlen', 'dstate'])
@triton.jit
def _selective_scan_fwd_v002(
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
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One program per (batch, d_tile)
    pid = tl.program_id(0)
    num_d_blocks = (dim + BLOCK_D - 1) // BLOCK_D
    b = pid // num_d_blocks
    d_block = pid % num_d_blocks
    d_start = d_block * BLOCK_D

    # Channel and state indices
    d_idx = d_start + tl.arange(0, BLOCK_D)  # [BLOCK_D]
    n_idx = tl.arange(0, BLOCK_N)             # [BLOCK_N]
    d_mask = d_idx < dim
    n_mask = n_idx < dstate

    # Load per-channel constants: D[d], delta_bias[d]
    D_vals = tl.load(D_ptr + d_idx, mask=d_mask, other=0.0).to(tl.float32)      # [BLOCK_D]
    dbias = tl.load(delta_bias_ptr + d_idx, mask=d_mask, other=0.0).to(tl.float32)  # [BLOCK_D]

    # Load A[d, n] — [BLOCK_D, BLOCK_N]
    A_vals = tl.load(
        A_ptr + d_idx[:, None] * stride_A_d + n_idx[None, :] * stride_A_n,
        mask=d_mask[:, None] & n_mask[None, :], other=0.0
    ).to(tl.float32)

    # State h[BLOCK_D, BLOCK_N] in FP32 registers
    h = tl.zeros([BLOCK_D, BLOCK_N], dtype=tl.float32)

    # Precompute batch base offsets
    u_base = u_ptr + b * stride_u_b
    delta_base = delta_ptr + b * stride_delta_b
    z_base = z_ptr + b * stride_z_b
    out_base = out_ptr + b * stride_out_b
    B_base = B_ptr + b * stride_B_b
    C_base = C_ptr + b * stride_C_b

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453

    # Sequential scan over L
    for l in range(seqlen):
        # Load u[b, d_idx, l], delta[b, d_idx, l], z[b, d_idx, l] — each [BLOCK_D]
        u_off = d_idx * stride_u_d + l * stride_u_l
        u_val = tl.load(u_base + u_off, mask=d_mask, other=0.0).to(tl.float32)

        delta_off = d_idx * stride_delta_d + l * stride_delta_l
        delta_val = tl.load(delta_base + delta_off, mask=d_mask, other=0.0).to(tl.float32)

        z_off = d_idx * stride_z_d + l * stride_z_l
        z_val = tl.load(z_base + z_off, mask=d_mask, other=0.0).to(tl.float32)

        # Load B[b, n_idx, l] and C[b, n_idx, l] — each [BLOCK_N], shared across D
        B_off = n_idx * stride_B_n + l * stride_B_l
        B_vals = tl.load(B_base + B_off, mask=n_mask, other=0.0).to(tl.float32)
        C_off = n_idx * stride_C_n + l * stride_C_l
        C_vals = tl.load(C_base + C_off, mask=n_mask, other=0.0).to(tl.float32)

        # softplus(delta + bias): log(1 + exp(x))
        delta_val = delta_val + dbias
        delta_val = tl.where(
            delta_val <= 20.0,
            tl.math.log2(1.0 + tl.math.exp2(delta_val * LOG2E)) * LN2,
            delta_val,
        )

        # Discretize
        # deltaA[BLOCK_D, BLOCK_N] = exp(A[BLOCK_D, BLOCK_N] * delta[BLOCK_D, 1])
        deltaA = tl.math.exp2(A_vals * delta_val[:, None] * LOG2E)
        # deltaBu[BLOCK_D, BLOCK_N] = delta[BLOCK_D, 1] * B[1, BLOCK_N] * u[BLOCK_D, 1]
        deltaBu = delta_val[:, None] * B_vals[None, :] * u_val[:, None]

        # State update: h = deltaA * h + deltaBu
        h = deltaA * h + deltaBu

        # Output: y[BLOCK_D] = sum_n(C[1, BLOCK_N] * h[BLOCK_D, BLOCK_N])
        y = tl.sum(C_vals[None, :] * h, axis=1)

        # D skip connection
        y = y + D_vals * u_val

        # z gate: out = y * silu(z) = y * z * sigmoid(z)
        out_val = y * z_val * tl.sigmoid(z_val)

        # Store output
        out_off = d_idx * stride_out_d + l * stride_out_l
        tl.store(out_base + out_off, out_val.to(tl.bfloat16), mask=d_mask)


def selective_scan_fn(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Triton selective scan forward with BLOCK_D tiling.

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

    # Grid: one program per (batch, d_tile). BLOCK_D chosen by autotune.
    grid = lambda meta: (batch * triton.cdiv(dim, meta['BLOCK_D']),)
    _selective_scan_fwd_v002[grid](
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
