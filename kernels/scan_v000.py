"""scan_v000: Simple correct Triton selective-scan forward.

Experiment e000 — baseline Triton kernel.
Hypothesis: Correct implementation matching CUDA fusion scope.
  Fuses: softplus(delta+bias), discretization, sequential scan, C·h, D skip, z gate.
  One program per (batch, d_inner). Sequential scan over L.
  BF16 inputs/outputs, FP32 state accumulation.

Expected: correct but slower than CUDA (no parallelism over L, no shared memory tricks).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _selective_scan_fwd_kernel(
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
    # BLOCK_N: d_state tile size (constexpr for static shapes)
    BLOCK_N: tl.constexpr,
):
    # One program per (b, d) pair
    pid = tl.program_id(0)
    b = pid // dim
    d = pid % dim

    # Load per-channel constants
    D_val = tl.load(D_ptr + d).to(tl.float32)
    dbias = tl.load(delta_bias_ptr + d).to(tl.float32)

    # Load A[d, :] — shape (N,)
    n_idx = tl.arange(0, BLOCK_N)
    A_vals = tl.load(A_ptr + d * stride_A_d + n_idx * stride_A_n, mask=n_idx < dstate, other=0.0)
    A_vals = A_vals.to(tl.float32)

    # Initialize state h[n] = 0
    h = tl.zeros([BLOCK_N], dtype=tl.float32)

    # Sequential scan over L
    for l in range(seqlen):
        # Load inputs at position l
        u_val = tl.load(u_ptr + b * stride_u_b + d * stride_u_d + l * stride_u_l).to(tl.float32)
        delta_val = tl.load(delta_ptr + b * stride_delta_b + d * stride_delta_d + l * stride_delta_l).to(tl.float32)
        z_val = tl.load(z_ptr + b * stride_z_b + d * stride_z_d + l * stride_z_l).to(tl.float32)

        # softplus(delta + delta_bias)
        delta_val = delta_val + dbias
        # softplus: log(1 + exp(x)), with linear regime for large x
        delta_val = tl.where(delta_val <= 20.0, tl.math.log2(1.0 + tl.math.exp2(delta_val * 1.4426950408889634)) * 0.6931471805599453, delta_val)

        # Load B[:, l] and C[:, l] for this batch — shape (N,)
        B_vals = tl.load(B_ptr + b * stride_B_b + n_idx * stride_B_n + l * stride_B_l, mask=n_idx < dstate, other=0.0)
        B_vals = B_vals.to(tl.float32)
        C_vals = tl.load(C_ptr + b * stride_C_b + n_idx * stride_C_n + l * stride_C_l, mask=n_idx < dstate, other=0.0)
        C_vals = C_vals.to(tl.float32)

        # Discretize
        # deltaA = exp(A * delta)
        deltaA = tl.math.exp2(A_vals * delta_val * 1.4426950408889634)  # exp(x) = exp2(x * log2(e))
        # deltaB_u = delta * B * u
        deltaBu = delta_val * B_vals * u_val

        # State update: h = deltaA * h + deltaBu
        h = deltaA * h + deltaBu

        # Output: y = sum(C * h)
        y = tl.sum(C_vals * h, axis=0)

        # D skip connection
        y = y + D_val * u_val

        # z gate: out = y * silu(z) = y * z * sigmoid(z)
        out_val = y * z_val * tl.sigmoid(z_val)

        # Store output (in input dtype)
        tl.store(out_ptr + b * stride_out_b + d * stride_out_d + l * stride_out_l, out_val.to(tl.bfloat16))


def selective_scan_fn(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Triton selective scan forward matching CUDA fusion scope.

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

    grid = (batch * dim,)
    _selective_scan_fwd_kernel[grid](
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
        num_warps=1,  # Single thread doing sequential work
        num_stages=1,
    )

    return out
