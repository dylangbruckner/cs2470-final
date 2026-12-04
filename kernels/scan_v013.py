"""scan_v013: Targeted config superset on v012 for large-N shapes.

Experiment e014 — Ideas queue #1 (targeted config superset).
Hypothesis: v012's config set lacks intermediate NB values for N>=64 shapes.
  N=128 is stuck at NB=128 BLOCK_L=16 (255 regs, 16% occupancy) or NB=8
  (only NB-blocked option after pruning). Adding NB in {16,32,64} with
  appropriate BLOCK_L gives the autotuner paths to ~128 regs and 33% occupancy
  for large-N shapes, without touching any N=16 behavior (strict superset).

Parent: scan_v012.py (e012)
Prior: e010 (rejected, dropped BLOCK_L=16), e012 (accepted, NB-blocking base)
Diff: Config set only. All v012 configs retained. Add NB in {16,32,64} x
  small BLOCK_L for shapes where BLOCK_N>=32. Enhanced prune limits per-shape
  config count. Kernel code identical to v012.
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
    # v007 fallback configs: NB matches each possible BLOCK_N value
    for nb in [16, 32, 64, 128]:
        for block_l in [16, 32, 64, 128]:
            configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb},
                                        num_warps=1, num_stages=1))
    # v012 NB-blocked configs: small NB, large BLOCK_L (for N=16 mainly)
    for nb in [2, 4, 8]:
        for block_l in [128, 256, 512]:
            for nw in [1, 2]:
                configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb},
                                            num_warps=nw, num_stages=1))
    # NEW: intermediate NB for large-N shapes (N>=32)
    # NB=16 with smaller BLOCK_L to keep registers reasonable
    for block_l in [32, 64, 128, 256]:
        configs.append(triton.Config({'BLOCK_L': block_l, 'NB': 16},
                                     num_warps=1, num_stages=1))
    # NB=32 with small BLOCK_L for N>=64
    for block_l in [16, 32, 64, 128]:
        configs.append(triton.Config({'BLOCK_L': block_l, 'NB': 32},
                                     num_warps=1, num_stages=1))
    # NB=64 with very small BLOCK_L for N=128
    for block_l in [16, 32, 64]:
        configs.append(triton.Config({'BLOCK_L': block_l, 'NB': 64},
                                     num_warps=1, num_stages=1))
    return configs


def _prune(configs, named_args, **kwargs):
    """Prune configs by BLOCK_N and scan-state size.

    Rules:
    - NB == BLOCK_N (v007 fallback): always keep
    - NB < BLOCK_N and NB <= 8 (v012 original): keep if BLOCK_N // NB <= 16
    - NB < BLOCK_N and NB >= 16 (new intermediate): keep if BLOCK_N // NB <= 16
      AND NB * BLOCK_L <= 2048 (scan state budget — above this, 255 regs)
    - Deduplicate across config sources
    """
    BLOCK_N = named_args.get('BLOCK_N') or kwargs.get('BLOCK_N')
    if BLOCK_N is None:
        return configs
    seen = set()
    pruned = []
    for c in configs:
        nb = c.kwargs['NB']
        bl = c.kwargs['BLOCK_L']
        nw = c.num_warps
        key = (nb, bl, nw)
        if key in seen:
            continue
        seen.add(key)
        if nb == BLOCK_N:
            pruned.append(c)
        elif nb < BLOCK_N and BLOCK_N // nb <= 16:
            if nb >= 16 and nb * bl > 2048:
                continue
            pruned.append(c)
    return pruned


@triton.autotune(
    configs=_configs(),
    key=['batch', 'dim', 'seqlen', 'dstate'],
    prune_configs_by={'early_config_prune': _prune},
)
@triton.jit
def _selective_scan_fwd_v013(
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

    # Per-channel constants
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

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453

    # Precompute pointer blocks — hoisted out of loop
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

    # Carry extraction mask (constexpr — compiler hoists)
    last_mask = (l_offs == (BLOCK_L - 1)).to(tl.float32)  # [BLOCK_L]

    num_full_chunks = seqlen // BLOCK_L

    if NB == BLOCK_N:
        # ========== v007 fallback: exact copy ==========
        n_idx = tl.arange(0, BLOCK_N)  # [BLOCK_N]
        n_mask = n_idx < dstate

        # Load A[d, :] — [BLOCK_N]
        A_n = tl.load(
            A_ptr + d * stride_A_d + n_idx * stride_A_n,
            mask=n_mask, other=0.0
        ).to(tl.float32)

        B_ptrs = B_base + n_idx[:, None] * stride_B_n + l_offs[None, :] * stride_B_l
        C_ptrs = C_base + n_idx[:, None] * stride_C_n + l_offs[None, :] * stride_C_l

        # === Main loop: full chunks — NO l_mask, NO padding tl.where ===
        for _chunk in range(num_full_chunks):
            u_chunk = tl.load(u_ptrs).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs).to(tl.float32)
            z_chunk = tl.load(z_ptrs).to(tl.float32)
            B_chunk = tl.load(B_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            C_chunk = tl.load(C_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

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

            h_all = prefix_a * h_carry[:, None] + prefix_b
            h_carry = tl.sum(h_all * last_mask[None, :], axis=1)

            y = tl.sum(C_chunk * h_all, axis=0)
            y = y + D_val * u_chunk
            out_chunk = y * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16))

            u_ptrs += u_adv
            delta_ptrs += delta_adv
            z_ptrs += z_adv
            out_ptrs += out_adv
            B_ptrs += B_adv
            C_ptrs += C_adv

        # === Remainder chunk (if seqlen % BLOCK_L != 0) — with masks ===
        remainder = seqlen - num_full_chunks * BLOCK_L
        if remainder > 0:
            l_mask = l_offs < remainder

            u_chunk = tl.load(u_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            z_chunk = tl.load(z_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            B_chunk = tl.load(B_ptrs, mask=n_mask[:, None] & l_mask[None, :], other=0.0).to(tl.float32)
            C_chunk = tl.load(C_ptrs, mask=n_mask[:, None] & l_mask[None, :], other=0.0).to(tl.float32)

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

            h_all = prefix_a * h_carry[:, None] + prefix_b
            y = tl.sum(C_chunk * h_all, axis=0)
            y = y + D_val * u_chunk
            out_chunk = y * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16), mask=l_mask)

    else:
        # ========== NB-blocked path: constexpr N-inner loop ==========
        n_full = tl.arange(0, BLOCK_N)   # [BLOCK_N] for carry gather/scatter
        nb_range = tl.arange(0, NB)       # [NB]
        A_base_ptr = A_ptr + d * stride_A_d
        NUM_N_BLOCKS: tl.constexpr = BLOCK_N // NB

        # === Main loop: full chunks ===
        for _chunk in range(num_full_chunks):
            # Load u, delta, z once per chunk — shared across N-blocks
            u_chunk = tl.load(u_ptrs).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs).to(tl.float32)
            z_chunk = tl.load(z_ptrs).to(tl.float32)

            delta_chunk = delta_chunk + dbias
            delta_chunk = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_chunk * LOG2E)) * LN2,
                delta_chunk,
            )

            y_acc = tl.zeros([BLOCK_L], dtype=tl.float32)

            B_chunk_base = B_base + (_chunk * BLOCK_L) * stride_B_l
            C_chunk_base = C_base + (_chunk * BLOCK_L) * stride_C_l

            # N-inner loop: constexpr-bounded, compiler unrolls with known nb_start
            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB  # constexpr per unrolled iteration
                n_abs = nb_range + nb_start  # [NB]
                n_valid = n_abs < dstate  # [NB]

                # Load A for this N-block
                A_nb = tl.load(
                    A_base_ptr + n_abs * stride_A_n,
                    mask=n_valid, other=0.0
                ).to(tl.float32)  # [NB]

                # Load B, C: [NB, BLOCK_L]
                B_nb = tl.load(
                    B_chunk_base + n_abs[:, None] * stride_B_n + l_offs[None, :] * stride_B_l,
                    mask=n_valid[:, None], other=0.0
                ).to(tl.float32)
                C_nb = tl.load(
                    C_chunk_base + n_abs[:, None] * stride_C_n + l_offs[None, :] * stride_C_l,
                    mask=n_valid[:, None], other=0.0
                ).to(tl.float32)

                # deltaA[NB, BLOCK_L] = exp(A[n] * delta[l])
                deltaA_nb = tl.math.exp2(A_nb[:, None] * delta_chunk[None, :] * LOG2E)
                # deltaBu[NB, BLOCK_L] = delta[l] * B[n, l] * u[l]
                deltaBu_nb = delta_chunk[None, :] * B_nb * u_chunk[None, :]

                # Mask invalid N to scan identity
                deltaA_nb = tl.where(n_valid[:, None], deltaA_nb, 1.0)
                deltaBu_nb = tl.where(n_valid[:, None], deltaBu_nb, 0.0)

                # [NB, BLOCK_L] scan along L
                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                # Gather carry for this N-block from h_carry[BLOCK_N]
                # sel is [NB, BLOCK_N], constexpr pattern (one-hot per row)
                sel = (n_full[None, :] == n_abs[:, None])
                h_nb = tl.sum(tl.where(sel, h_carry[None, :], 0.0), axis=1)  # [NB]

                # Apply carry from previous chunk
                h_all = prefix_a * h_nb[:, None] + prefix_b  # [NB, BLOCK_L]

                # Extract new carry (last L element per N row)
                new_carry_nb = tl.sum(h_all * last_mask[None, :], axis=1)  # [NB]

                # Scatter new carry back to h_carry
                scatter_sel = (n_full[:, None] == n_abs[None, :])  # [BLOCK_N, NB]
                h_update = tl.sum(tl.where(scatter_sel, new_carry_nb[None, :], 0.0), axis=1)
                is_updated = tl.sum(scatter_sel.to(tl.float32), axis=1) > 0
                h_carry = tl.where(is_updated, h_update, h_carry)

                # Accumulate output
                y_acc += tl.sum(C_nb * h_all, axis=0)  # [BLOCK_L]

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16))

            u_ptrs += u_adv
            delta_ptrs += delta_adv
            z_ptrs += z_adv
            out_ptrs += out_adv

        # === Remainder chunk ===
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

            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB
                n_abs = nb_range + nb_start
                n_valid = n_abs < dstate

                A_nb = tl.load(
                    A_base_ptr + n_abs * stride_A_n,
                    mask=n_valid, other=0.0
                ).to(tl.float32)

                B_nb = tl.load(
                    B_chunk_base + n_abs[:, None] * stride_B_n + l_offs[None, :] * stride_B_l,
                    mask=n_valid[:, None] & l_mask[None, :], other=0.0
                ).to(tl.float32)
                C_nb = tl.load(
                    C_chunk_base + n_abs[:, None] * stride_C_n + l_offs[None, :] * stride_C_l,
                    mask=n_valid[:, None] & l_mask[None, :], other=0.0
                ).to(tl.float32)

                deltaA_nb = tl.math.exp2(A_nb[:, None] * delta_chunk[None, :] * LOG2E)
                deltaBu_nb = delta_chunk[None, :] * B_nb * u_chunk[None, :]

                deltaA_nb = tl.where(n_valid[:, None] & l_mask[None, :], deltaA_nb, 1.0)
                deltaBu_nb = tl.where(n_valid[:, None] & l_mask[None, :], deltaBu_nb, 0.0)

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                sel = (n_full[None, :] == n_abs[:, None])
                h_nb = tl.sum(tl.where(sel, h_carry[None, :], 0.0), axis=1)
                h_all = prefix_a * h_nb[:, None] + prefix_b
                new_carry_nb = tl.sum(h_all * last_mask[None, :], axis=1)

                scatter_sel = (n_full[:, None] == n_abs[None, :])
                h_update = tl.sum(tl.where(scatter_sel, new_carry_nb[None, :], 0.0), axis=1)
                is_updated = tl.sum(scatter_sel.to(tl.float32), axis=1) > 0
                h_carry = tl.where(is_updated, h_update, h_carry)

                y_acc += tl.sum(C_nb * h_all, axis=0)

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16), mask=l_mask)


def selective_scan_fn(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Triton selective scan forward with expanded config superset for large-N shapes.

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
    _selective_scan_fwd_v013[grid](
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
