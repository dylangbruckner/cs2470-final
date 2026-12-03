"""scan_v011: BLOCK_D tiling on v007 chunked-scan base for B/C load sharing.

Experiment e011 — Ideas queue #1 (Small-shape fix via BLOCK_D).
Hypothesis: Small-L shapes are bottlenecked by per-program B/C memory traffic.
  With BLOCK_D in {1,2,4}, B and C are loaded once per L-chunk and shared across
  D channels via an inner D-loop. BLOCK_D=1 is v007 behavior (single channel).
  Key diff from e002: v007 base has coalesced loads (e004+), so B/C sharing
  actually reduces unique DRAM traffic.
  Uses 2D carries tensor [BLOCK_D, BLOCK_N] updated via tl.where per D channel.

Parent: scan_v007.py (e007)
Expected: L=512 shapes 10-20% improvement; large-L within noise. Geomean 2-5% over v007.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _scan_combine(a_left, b_left, a_right, b_right):
    return a_left * a_right, a_right * b_left + b_right


def _configs():
    configs = []
    for block_d in [1, 2, 4]:
        for block_l in [16, 32, 64, 128]:
            configs.append(triton.Config(
                {'BLOCK_D': block_d, 'BLOCK_L': block_l},
                num_warps=1, num_stages=1,
            ))
    return configs


@triton.autotune(configs=_configs(), key=['batch', 'dim', 'seqlen', 'dstate'])
@triton.jit
def _selective_scan_fwd_v011(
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
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    n_d_groups = (dim + BLOCK_D - 1) // BLOCK_D
    b = pid // n_d_groups
    d_group = pid % n_d_groups
    d_start = d_group * BLOCK_D

    n_idx = tl.arange(0, BLOCK_N)
    n_mask = n_idx < dstate
    l_offs = tl.arange(0, BLOCK_L)
    last_mask = (l_offs == (BLOCK_L - 1)).to(tl.float32)

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453

    # --- Per-D-channel constants (loaded once) ---
    # D_vals[BLOCK_D], dbias_vals[BLOCK_D], A_vals[BLOCK_D, BLOCK_N]
    # We use static_range to load them into separate register variables
    d_indices = tl.arange(0, BLOCK_D)

    # B/C base pointer for this batch element
    B_base = B_ptr + b * stride_B_b
    C_base = C_ptr + b * stride_C_b

    # B/C pointer block (shared across D channels)
    B_ptrs = B_base + n_idx[:, None] * stride_B_n + l_offs[None, :] * stride_B_l
    C_ptrs = C_base + n_idx[:, None] * stride_C_n + l_offs[None, :] * stride_C_l
    B_adv = BLOCK_L * stride_B_l
    C_adv = BLOCK_L * stride_C_l

    # Carries: [BLOCK_D, BLOCK_N] — updated per D channel per chunk
    carries = tl.zeros([BLOCK_D, BLOCK_N], dtype=tl.float32)

    num_full_chunks = seqlen // BLOCK_L
    remainder = seqlen - num_full_chunks * BLOCK_L

    # === Main loop: full chunks ===
    for _chunk in range(num_full_chunks):
        # Load B, C once per chunk (shared across D channels)
        B_chunk = tl.load(B_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
        C_chunk = tl.load(C_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

        # Inner D-loop: process each D channel using shared B/C
        for d_off in tl.static_range(0, BLOCK_D):
            d = d_start + d_off
            if d < dim:
                # Per-channel constants
                D_val = tl.load(D_ptr + d).to(tl.float32)
                dbias = tl.load(delta_bias_ptr + d).to(tl.float32)
                A_n = tl.load(
                    A_ptr + d * stride_A_d + n_idx * stride_A_n,
                    mask=n_mask, other=0.0
                ).to(tl.float32)

                # Per-channel data for this chunk
                u_off = u_ptr + b * stride_u_b + d * stride_u_d + _chunk * BLOCK_L * stride_u_l
                delta_off = delta_ptr + b * stride_delta_b + d * stride_delta_d + _chunk * BLOCK_L * stride_delta_l
                z_off = z_ptr + b * stride_z_b + d * stride_z_d + _chunk * BLOCK_L * stride_z_l
                out_off = out_ptr + b * stride_out_b + d * stride_out_d + _chunk * BLOCK_L * stride_out_l

                u_chunk = tl.load(u_off + l_offs * stride_u_l).to(tl.float32)
                delta_chunk = tl.load(delta_off + l_offs * stride_delta_l).to(tl.float32)
                z_chunk = tl.load(z_off + l_offs * stride_z_l).to(tl.float32)

                # Softplus(delta + bias)
                delta_chunk = delta_chunk + dbias
                delta_chunk = tl.where(
                    delta_chunk <= 20.0,
                    tl.math.log2(1.0 + tl.math.exp2(delta_chunk * LOG2E)) * LN2,
                    delta_chunk,
                )

                deltaA = tl.math.exp2(A_n[:, None] * delta_chunk[None, :] * LOG2E)
                deltaBu = delta_chunk[None, :] * B_chunk * u_chunk[None, :]

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA, deltaBu), axis=1, combine_fn=_scan_combine
                )

                # Extract carry for this D channel via masked sum
                d_sel = (d_indices == d_off)[:, None].to(tl.float32)  # [BLOCK_D, 1]
                h_carry = tl.sum(carries * d_sel, axis=0)  # [BLOCK_N]
                h_all = prefix_a * h_carry[:, None] + prefix_b
                new_carry = tl.sum(h_all * last_mask[None, :], axis=1)

                # Update carry in 2D tensor
                carries = tl.where(
                    d_sel > 0.5,
                    new_carry[None, :],
                    carries,
                )

                y = tl.sum(C_chunk * h_all, axis=0)
                y = y + D_val * u_chunk
                out_chunk = y * z_chunk * tl.sigmoid(z_chunk)

                tl.store(out_off + l_offs * stride_out_l, out_chunk.to(tl.bfloat16))

        # Advance shared B/C pointers
        B_ptrs += B_adv
        C_ptrs += C_adv

    # === Remainder chunk ===
    if remainder > 0:
        l_mask = l_offs < remainder

        B_chunk = tl.load(B_ptrs, mask=n_mask[:, None] & l_mask[None, :], other=0.0).to(tl.float32)
        C_chunk = tl.load(C_ptrs, mask=n_mask[:, None] & l_mask[None, :], other=0.0).to(tl.float32)

        for d_off in tl.static_range(0, BLOCK_D):
            d = d_start + d_off
            if d < dim:
                D_val = tl.load(D_ptr + d).to(tl.float32)
                dbias = tl.load(delta_bias_ptr + d).to(tl.float32)
                A_n = tl.load(
                    A_ptr + d * stride_A_d + n_idx * stride_A_n,
                    mask=n_mask, other=0.0
                ).to(tl.float32)

                u_off = u_ptr + b * stride_u_b + d * stride_u_d + num_full_chunks * BLOCK_L * stride_u_l
                delta_off = delta_ptr + b * stride_delta_b + d * stride_delta_d + num_full_chunks * BLOCK_L * stride_delta_l
                z_off = z_ptr + b * stride_z_b + d * stride_z_d + num_full_chunks * BLOCK_L * stride_z_l
                out_off = out_ptr + b * stride_out_b + d * stride_out_d + num_full_chunks * BLOCK_L * stride_out_l

                u_chunk = tl.load(u_off + l_offs * stride_u_l, mask=l_mask, other=0.0).to(tl.float32)
                delta_chunk = tl.load(delta_off + l_offs * stride_delta_l, mask=l_mask, other=0.0).to(tl.float32)
                z_chunk = tl.load(z_off + l_offs * stride_z_l, mask=l_mask, other=0.0).to(tl.float32)

                delta_chunk = delta_chunk + dbias
                delta_chunk = tl.where(
                    delta_chunk <= 20.0,
                    tl.math.log2(1.0 + tl.math.exp2(delta_chunk * LOG2E)) * LN2,
                    delta_chunk,
                )

                deltaA = tl.math.exp2(A_n[:, None] * delta_chunk[None, :] * LOG2E)
                deltaBu = delta_chunk[None, :] * B_chunk * u_chunk[None, :]

                deltaA = tl.where(l_mask[None, :], deltaA, 1.0)
                deltaBu = tl.where(l_mask[None, :], deltaBu, 0.0)

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA, deltaBu), axis=1, combine_fn=_scan_combine
                )

                d_sel = (d_indices == d_off)[:, None].to(tl.float32)
                h_carry = tl.sum(carries * d_sel, axis=0)
                h_all = prefix_a * h_carry[:, None] + prefix_b

                y = tl.sum(C_chunk * h_all, axis=0)
                y = y + D_val * u_chunk
                out_chunk = y * z_chunk * tl.sigmoid(z_chunk)

                tl.store(out_off + l_offs * stride_out_l, out_chunk.to(tl.bfloat16), mask=l_mask)


def selective_scan_fn(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Triton selective scan forward with BLOCK_D tiling for B/C load sharing.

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

    grid = lambda META: (batch * ((dim + META['BLOCK_D'] - 1) // META['BLOCK_D']),)
    _selective_scan_fwd_v011[grid](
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
