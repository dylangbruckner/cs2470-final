"""scan_v009: CUDA-style N-inner loop with batched 2D scans [NB, BLOCK_L].

Experiment e009 — Ideas queue #1 (CUDA-style mapping, batched variant).
Hypothesis: Loop over N in small blocks NB={1,2,4} inside each L-chunk.
  Each N-block does a [NB, BLOCK_L] 2D associative_scan along L (axis=1).
  Larger BLOCK_L (128-512) reduces chunk count and carry overhead.
  NB>1 amortizes scan overhead across states vs e008's per-state 1D scans.

Parent: scan_v007.py (e007)
Diff vs e008: e008 always NB=1 (16 separate 1D scans, high per-chunk overhead).
  e009 batches NB states per scan, NB-fold less scan setup cost.
Expected: instructions/element down from 84 toward 40-60. Regs < 128.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _scan_combine(a_left, b_left, a_right, b_right):
    """Combine for linear recurrence h[t] = a[t]*h[t-1] + b[t].

    (a_l, b_l) o (a_r, b_r) = (a_l * a_r, a_r * b_l + b_r)
    """
    return a_left * a_right, a_right * b_left + b_right


def _configs():
    configs = []
    # NB x BLOCK_L combos targeting <128 regs
    for nb, block_l in [
        (1, 128), (1, 256), (1, 512),
        (2, 64), (2, 128), (2, 256),
        (4, 64), (4, 128),
    ]:
        configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb},
                                     num_warps=1, num_stages=1))
    return configs


@triton.autotune(configs=_configs(), key=['batch', 'dim', 'seqlen', 'dstate'])
@triton.jit
def _selective_scan_fwd_v009(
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
    NB: tl.constexpr,
):
    # One program per (batch, d_channel) — BLOCK_D=1
    pid = tl.program_id(0)
    b = pid // dim
    d = pid % dim

    # State indices for carry management
    n_idx = tl.arange(0, BLOCK_N)  # [BLOCK_N]
    nb_idx = tl.arange(0, NB)      # [NB]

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
        # Load u, delta, z once per chunk [BLOCK_L] — shared across all N-blocks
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

        # === N-inner loop: batched 2D scans, NB states per iteration ===
        for nb_start in range(0, BLOCK_N, NB):
            # Validity mask for N states in this block
            n_valid = (nb_start + nb_idx) < dstate  # [NB]

            # Load A[d, nb_start:nb_start+NB]
            A_nb = tl.load(
                A_base + (nb_start + nb_idx) * stride_A_n,
                mask=n_valid, other=0.0
            ).to(tl.float32)  # [NB]

            # Load B, C: [NB, BLOCK_L]
            B_nb = tl.load(
                B_chunk_base + (nb_start + nb_idx[:, None]) * stride_B_n + l_offs[None, :] * stride_B_l,
                mask=n_valid[:, None], other=0.0
            ).to(tl.float32)
            C_nb = tl.load(
                C_chunk_base + (nb_start + nb_idx[:, None]) * stride_C_n + l_offs[None, :] * stride_C_l,
                mask=n_valid[:, None], other=0.0
            ).to(tl.float32)

            # deltaA[NB, BLOCK_L] = exp(A[n] * delta[l])
            deltaA_nb = tl.math.exp2(A_nb[:, None] * delta_chunk[None, :] * LOG2E)
            # deltaBu[NB, BLOCK_L] = delta[l] * B[n, l] * u[l]
            deltaBu_nb = delta_chunk[None, :] * B_nb * u_chunk[None, :]

            # Mask invalid N rows to scan identity
            deltaA_nb = tl.where(n_valid[:, None], deltaA_nb, 1.0)
            deltaBu_nb = tl.where(n_valid[:, None], deltaBu_nb, 0.0)

            # 2D associative scan over L (axis=1)
            prefix_a, prefix_b = tl.associative_scan(
                (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
            )

            # Extract carries for this N-block from h_carry[BLOCK_N]
            # sel[NB, BLOCK_N]: one-hot gather matrix
            sel = (n_idx[None, :] == (nb_start + nb_idx[:, None]))  # [NB, BLOCK_N]
            h_nb = tl.sum(h_carry[None, :] * sel.to(tl.float32), axis=1)  # [NB]

            # Apply carry from previous chunk
            h_all = prefix_a * h_nb[:, None] + prefix_b  # [NB, BLOCK_L]

            # Update carry: last element of each row
            new_carry_nb = tl.sum(h_all * last_mask[None, :], axis=1)  # [NB]

            # Scatter back to h_carry
            update_vals = tl.sum(sel.to(tl.float32) * new_carry_nb[:, None], axis=0)  # [BLOCK_N]
            is_updated = tl.sum(sel.to(tl.float32), axis=0) > 0  # [BLOCK_N]
            h_carry = tl.where(is_updated, update_vals, h_carry)

            # Accumulate output: y += sum_n(C[n,l] * h[n,l])
            y_acc += tl.sum(C_nb * h_all, axis=0)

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

        for nb_start in range(0, BLOCK_N, NB):
            n_valid = (nb_start + nb_idx) < dstate

            A_nb = tl.load(
                A_base + (nb_start + nb_idx) * stride_A_n,
                mask=n_valid, other=0.0
            ).to(tl.float32)

            B_nb = tl.load(
                B_chunk_base + (nb_start + nb_idx[:, None]) * stride_B_n + l_offs[None, :] * stride_B_l,
                mask=n_valid[:, None] & l_mask[None, :], other=0.0
            ).to(tl.float32)
            C_nb = tl.load(
                C_chunk_base + (nb_start + nb_idx[:, None]) * stride_C_n + l_offs[None, :] * stride_C_l,
                mask=n_valid[:, None] & l_mask[None, :], other=0.0
            ).to(tl.float32)

            deltaA_nb = tl.math.exp2(A_nb[:, None] * delta_chunk[None, :] * LOG2E)
            deltaBu_nb = delta_chunk[None, :] * B_nb * u_chunk[None, :]

            # Pad invalid positions to scan identity
            deltaA_nb = tl.where(n_valid[:, None] & l_mask[None, :], deltaA_nb, 1.0)
            deltaBu_nb = tl.where(n_valid[:, None] & l_mask[None, :], deltaBu_nb, 0.0)

            prefix_a, prefix_b = tl.associative_scan(
                (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
            )

            sel = (n_idx[None, :] == (nb_start + nb_idx[:, None]))
            h_nb = tl.sum(h_carry[None, :] * sel.to(tl.float32), axis=1)

            h_all = prefix_a * h_nb[:, None] + prefix_b
            new_carry_nb = tl.sum(h_all * last_mask[None, :], axis=1)

            update_vals = tl.sum(sel.to(tl.float32) * new_carry_nb[:, None], axis=0)
            is_updated = tl.sum(sel.to(tl.float32), axis=0) > 0
            h_carry = tl.where(is_updated, update_vals, h_carry)

            y_acc += tl.sum(C_nb * h_all, axis=0)

        y_acc = y_acc + D_val * u_chunk
        out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
        tl.store(out_ptrs, out_chunk.to(tl.bfloat16), mask=l_mask)


def selective_scan_fn(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Triton selective scan forward with CUDA-style N-inner batched scan.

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
    _selective_scan_fwd_v009[grid](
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
