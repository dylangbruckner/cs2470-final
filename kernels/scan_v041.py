"""scan_v041: D-blocking retry — BLOCK_D=2 shares B/C loads across d-channels.

Experiment e046 — D-blocking on L4 with v036 base.
Parent: scan_v036.py (e040)

Prior: e002 (A10G pre-v007, autotuner chose BD=1), e011 (A10G v007,
carry overhead offset savings, neutral).
Diff: L4 target (power-capped issue-bound), v036 base (NB-blocking +
log2 softplus + strength reduction), BD=2 constrained to BL<=128
to stay within 255 reg/thread limit.

Change: in NB-blocked path, each program handles BLOCK_D adjacent
d-channels. B/C loaded once per NB-block, shared across d-channels.
When BLOCK_D=1: code identical to v036.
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


# ============================================================
# Small-N kernel: handles dstate < 32
# ============================================================

def _configs_small():
    configs = []
    # v007 fallback configs: NB matches each possible BLOCK_N value (BLOCK_D=1 always)
    for nb in [16, 32, 64, 128]:
        for block_l in [16, 32, 64, 128]:
            configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb, 'BLOCK_D': 1},
                                        num_warps=1, num_stages=1))
    # NB < BLOCK_N configs, BLOCK_D=1: existing configs
    for nb in [2, 4, 8]:
        for block_l in [128, 256, 512]:
            for nw in [1, 2]:
                configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb, 'BLOCK_D': 1},
                                            num_warps=nw, num_stages=1))
    # NB < BLOCK_N configs, BLOCK_D=2: BL <= 128 to fit in 255 regs
    for nb in [2, 4, 8]:
        for block_l in [64, 128]:
            configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb, 'BLOCK_D': 2},
                                        num_warps=1, num_stages=1))
    return configs


def _prune_small(configs, named_args, **kwargs):
    """Keep valid NB and BLOCK_D configs."""
    BLOCK_N = named_args.get('BLOCK_N') or kwargs.get('BLOCK_N')
    if BLOCK_N is None:
        return configs
    pruned = []
    for c in configs:
        nb = c.kwargs['NB']
        bd = c.kwargs.get('BLOCK_D', 1)
        # NB == BLOCK_N: v007 fallback, only BD=1
        if nb == BLOCK_N and bd == 1:
            pruned.append(c)
        # NB < BLOCK_N: NB-blocked path
        elif nb < BLOCK_N and BLOCK_N // nb <= 16:
            pruned.append(c)
    return pruned


@triton.autotune(
    configs=_configs_small(),
    key=['batch', 'dim', 'seqlen', 'dstate'],
    prune_configs_by={'early_config_prune': _prune_small},
)
@triton.jit
def _selective_scan_fwd_small(
    # Pointers
    u_ptr, delta_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, delta_bias_ptr, out_ptr,
    # Dimensions
    batch, dim, seqlen, dstate,
    # Constexpr block sizes
    BLOCK_N: tl.constexpr,
    BLOCK_L: tl.constexpr,
    NB: tl.constexpr,
    EVEN_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # ---- Compute strides from dims (all tensors contiguous) ----
    stride_bdl_b = dim * seqlen
    stride_bdl_d = seqlen
    stride_bnl_b = dstate * seqlen
    stride_bnl_n = seqlen
    stride_a_d = dstate

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453

    l_offs = tl.arange(0, BLOCK_L)
    is_last = (l_offs == (BLOCK_L - 1))
    adv = BLOCK_L
    num_full_chunks = seqlen // BLOCK_L

    if NB == BLOCK_N:
        # ========== v007 fallback path (BLOCK_D always 1) ==========
        pid = tl.program_id(0)
        b = pid // dim
        d = pid % dim

        D_val = tl.load(D_ptr + d).to(tl.float32)
        dbias = tl.load(delta_bias_ptr + d).to(tl.float32)
        h_carry = tl.zeros([BLOCK_N], dtype=tl.float32)

        u_base = u_ptr + b * stride_bdl_b + d * stride_bdl_d
        delta_base = delta_ptr + b * stride_bdl_b + d * stride_bdl_d
        z_base = z_ptr + b * stride_bdl_b + d * stride_bdl_d
        out_base = out_ptr + b * stride_bdl_b + d * stride_bdl_d
        B_base = B_ptr + b * stride_bnl_b
        C_base = C_ptr + b * stride_bnl_b

        n_idx = tl.arange(0, BLOCK_N)
        if EVEN_N:
            A_n = tl.load(A_ptr + d * stride_a_d + n_idx).to(tl.float32)
        else:
            n_mask = n_idx < dstate
            A_n = tl.load(A_ptr + d * stride_a_d + n_idx, mask=n_mask, other=0.0).to(tl.float32)

        u_ptrs = u_base + l_offs
        delta_ptrs = delta_base + l_offs
        z_ptrs = z_base + l_offs
        out_ptrs = out_base + l_offs
        B_ptrs = B_base + n_idx[:, None] * stride_bnl_n + l_offs[None, :]
        C_ptrs = C_base + n_idx[:, None] * stride_bnl_n + l_offs[None, :]

        for _chunk in range(num_full_chunks):
            u_chunk = tl.load(u_ptrs).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs).to(tl.float32)
            z_chunk = tl.load(z_ptrs).to(tl.float32)
            if EVEN_N:
                B_chunk = tl.load(B_ptrs).to(tl.float32)
                C_chunk = tl.load(C_ptrs).to(tl.float32)
            else:
                B_chunk = tl.load(B_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
                C_chunk = tl.load(C_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

            delta_chunk = delta_chunk + dbias
            delta_log2e = delta_chunk * LOG2E
            log2_sp = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e)),
                delta_log2e,
            )
            deltaA = tl.math.exp2(A_n[:, None] * log2_sp[None, :])
            delta_sp = log2_sp * LN2
            sp_u = delta_sp * u_chunk
            deltaBu = sp_u[None, :] * B_chunk

            prefix_a, prefix_b = tl.associative_scan(
                (deltaA, deltaBu), axis=1, combine_fn=_scan_combine
            )
            h_all = prefix_a * h_carry[:, None] + prefix_b
            h_carry = tl.sum(tl.where(is_last[None, :], h_all, 0.0), axis=1)

            y = tl.sum(C_chunk * h_all, axis=0)
            y = y + D_val * u_chunk
            out_chunk = y * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16))

            u_ptrs += adv
            delta_ptrs += adv
            z_ptrs += adv
            out_ptrs += adv
            B_ptrs += adv
            C_ptrs += adv

        remainder = seqlen - num_full_chunks * BLOCK_L
        if remainder > 0:
            l_mask = l_offs < remainder
            u_chunk = tl.load(u_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            z_chunk = tl.load(z_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            if EVEN_N:
                B_chunk = tl.load(B_ptrs, mask=l_mask[None, :], other=0.0).to(tl.float32)
                C_chunk = tl.load(C_ptrs, mask=l_mask[None, :], other=0.0).to(tl.float32)
            else:
                B_chunk = tl.load(B_ptrs, mask=n_mask[:, None] & l_mask[None, :], other=0.0).to(tl.float32)
                C_chunk = tl.load(C_ptrs, mask=n_mask[:, None] & l_mask[None, :], other=0.0).to(tl.float32)

            delta_chunk = delta_chunk + dbias
            delta_log2e = delta_chunk * LOG2E
            log2_sp = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e)),
                delta_log2e,
            )
            deltaA = tl.math.exp2(A_n[:, None] * log2_sp[None, :])
            delta_sp = log2_sp * LN2
            sp_u = delta_sp * u_chunk
            deltaBu = sp_u[None, :] * B_chunk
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

    elif BLOCK_D == 1:
        # ========== NB-blocked path, BLOCK_D=1 (identical to v036) ==========
        pid = tl.program_id(0)
        b = pid // dim
        d = pid % dim

        D_val = tl.load(D_ptr + d).to(tl.float32)
        dbias = tl.load(delta_bias_ptr + d).to(tl.float32)

        u_base = u_ptr + b * stride_bdl_b + d * stride_bdl_d
        delta_base = delta_ptr + b * stride_bdl_b + d * stride_bdl_d
        z_base = z_ptr + b * stride_bdl_b + d * stride_bdl_d
        out_base = out_ptr + b * stride_bdl_b + d * stride_bdl_d
        B_base = B_ptr + b * stride_bnl_b
        C_base = C_ptr + b * stride_bnl_b

        nb_range = tl.arange(0, NB)
        A_base_ptr = A_ptr + d * stride_a_d
        NUM_N_BLOCKS: tl.constexpr = BLOCK_N // NB

        h_carry_2d = tl.zeros([NUM_N_BLOCKS, NB], dtype=tl.float32)
        nb_idx = tl.arange(0, NUM_N_BLOCKS)

        u_ptrs = u_base + l_offs
        delta_ptrs = delta_base + l_offs
        z_ptrs = z_base + l_offs
        out_ptrs = out_base + l_offs

        for _chunk in range(num_full_chunks):
            u_chunk = tl.load(u_ptrs).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs).to(tl.float32)
            z_chunk = tl.load(z_ptrs).to(tl.float32)

            delta_chunk = delta_chunk + dbias
            delta_log2e = delta_chunk * LOG2E
            log2_sp = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e)),
                delta_log2e,
            )
            delta_sp = log2_sp * LN2
            sp_u = delta_sp * u_chunk

            y_acc = tl.zeros([BLOCK_L], dtype=tl.float32)
            B_chunk_base = B_base + (_chunk * BLOCK_L)
            C_chunk_base = C_base + (_chunk * BLOCK_L)

            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB
                n_abs = nb_range + nb_start

                if EVEN_N:
                    A_nb = tl.load(A_base_ptr + n_abs).to(tl.float32)
                    B_nb = tl.load(
                        B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :]
                    ).to(tl.float32)
                    C_nb = tl.load(
                        C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :]
                    ).to(tl.float32)
                else:
                    n_valid = n_abs < dstate
                    A_nb = tl.load(A_base_ptr + n_abs, mask=n_valid, other=0.0).to(tl.float32)
                    B_nb = tl.load(
                        B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=n_valid[:, None], other=0.0
                    ).to(tl.float32)
                    C_nb = tl.load(
                        C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=n_valid[:, None], other=0.0
                    ).to(tl.float32)

                deltaA_nb = tl.math.exp2(A_nb[:, None] * log2_sp[None, :])
                deltaBu_nb = sp_u[None, :] * B_nb

                if not EVEN_N:
                    deltaA_nb = tl.where(n_valid[:, None], deltaA_nb, 1.0)
                    deltaBu_nb = tl.where(n_valid[:, None], deltaBu_nb, 0.0)

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                row_mask = (nb_idx == _nb_i)[:, None]
                h_nb = tl.sum(tl.where(row_mask, h_carry_2d, 0.0), axis=0)
                h_all = prefix_a * h_nb[:, None] + prefix_b
                new_carry_nb = tl.sum(tl.where(is_last[None, :], h_all, 0.0), axis=1)
                h_carry_2d = tl.where(row_mask, new_carry_nb[None, :], h_carry_2d)
                y_acc += tl.sum(C_nb * h_all, axis=0)

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16))

            u_ptrs += adv
            delta_ptrs += adv
            z_ptrs += adv
            out_ptrs += adv

        remainder = seqlen - num_full_chunks * BLOCK_L
        if remainder > 0:
            l_mask = l_offs < remainder
            u_chunk = tl.load(u_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            z_chunk = tl.load(z_ptrs, mask=l_mask, other=0.0).to(tl.float32)

            delta_chunk = delta_chunk + dbias
            delta_log2e = delta_chunk * LOG2E
            log2_sp = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e)),
                delta_log2e,
            )
            delta_sp = log2_sp * LN2
            sp_u = delta_sp * u_chunk

            y_acc = tl.zeros([BLOCK_L], dtype=tl.float32)
            B_chunk_base = B_base + (num_full_chunks * BLOCK_L)
            C_chunk_base = C_base + (num_full_chunks * BLOCK_L)

            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB
                n_abs = nb_range + nb_start

                if EVEN_N:
                    A_nb = tl.load(A_base_ptr + n_abs).to(tl.float32)
                    B_nb = tl.load(
                        B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=l_mask[None, :], other=0.0
                    ).to(tl.float32)
                    C_nb = tl.load(
                        C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=l_mask[None, :], other=0.0
                    ).to(tl.float32)
                else:
                    n_valid = n_abs < dstate
                    A_nb = tl.load(A_base_ptr + n_abs, mask=n_valid, other=0.0).to(tl.float32)
                    B_nb = tl.load(
                        B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=n_valid[:, None] & l_mask[None, :], other=0.0
                    ).to(tl.float32)
                    C_nb = tl.load(
                        C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=n_valid[:, None] & l_mask[None, :], other=0.0
                    ).to(tl.float32)

                deltaA_nb = tl.math.exp2(A_nb[:, None] * log2_sp[None, :])
                deltaBu_nb = sp_u[None, :] * B_nb
                if EVEN_N:
                    deltaA_nb = tl.where(l_mask[None, :], deltaA_nb, 1.0)
                    deltaBu_nb = tl.where(l_mask[None, :], deltaBu_nb, 0.0)
                else:
                    deltaA_nb = tl.where(n_valid[:, None] & l_mask[None, :], deltaA_nb, 1.0)
                    deltaBu_nb = tl.where(n_valid[:, None] & l_mask[None, :], deltaBu_nb, 0.0)

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )
                row_mask = (nb_idx == _nb_i)[:, None]
                h_nb = tl.sum(tl.where(row_mask, h_carry_2d, 0.0), axis=0)
                h_all = prefix_a * h_nb[:, None] + prefix_b
                new_carry_nb = tl.sum(tl.where(is_last[None, :], h_all, 0.0), axis=1)
                h_carry_2d = tl.where(row_mask, new_carry_nb[None, :], h_carry_2d)
                y_acc += tl.sum(C_nb * h_all, axis=0)

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16), mask=l_mask)

    else:
        # ========== NB-blocked path, BLOCK_D=2: share B/C across 2 d-channels ==========
        # Grid: batch * (dim // BLOCK_D) programs
        pid = tl.program_id(0)
        dim_tiles = dim // BLOCK_D  # all shapes have even dim
        b = pid // dim_tiles
        d_tile = pid % dim_tiles
        d0 = d_tile * BLOCK_D
        d1 = d0 + 1

        # Per-channel constants for d0 and d1
        D_val_0 = tl.load(D_ptr + d0).to(tl.float32)
        D_val_1 = tl.load(D_ptr + d1).to(tl.float32)
        dbias_0 = tl.load(delta_bias_ptr + d0).to(tl.float32)
        dbias_1 = tl.load(delta_bias_ptr + d1).to(tl.float32)

        # Base pointers per d-channel
        u_base_0 = u_ptr + b * stride_bdl_b + d0 * stride_bdl_d
        u_base_1 = u_ptr + b * stride_bdl_b + d1 * stride_bdl_d
        delta_base_0 = delta_ptr + b * stride_bdl_b + d0 * stride_bdl_d
        delta_base_1 = delta_ptr + b * stride_bdl_b + d1 * stride_bdl_d
        z_base_0 = z_ptr + b * stride_bdl_b + d0 * stride_bdl_d
        z_base_1 = z_ptr + b * stride_bdl_b + d1 * stride_bdl_d
        out_base_0 = out_ptr + b * stride_bdl_b + d0 * stride_bdl_d
        out_base_1 = out_ptr + b * stride_bdl_b + d1 * stride_bdl_d

        # B/C base (shared across d-channels)
        B_base = B_ptr + b * stride_bnl_b
        C_base = C_ptr + b * stride_bnl_b

        nb_range = tl.arange(0, NB)
        NUM_N_BLOCKS: tl.constexpr = BLOCK_N // NB
        nb_idx = tl.arange(0, NUM_N_BLOCKS)

        # Carry state per d-channel
        h_carry_2d_0 = tl.zeros([NUM_N_BLOCKS, NB], dtype=tl.float32)
        h_carry_2d_1 = tl.zeros([NUM_N_BLOCKS, NB], dtype=tl.float32)

        # Pointer blocks per d-channel
        u_ptrs_0 = u_base_0 + l_offs
        u_ptrs_1 = u_base_1 + l_offs
        delta_ptrs_0 = delta_base_0 + l_offs
        delta_ptrs_1 = delta_base_1 + l_offs
        z_ptrs_0 = z_base_0 + l_offs
        z_ptrs_1 = z_base_1 + l_offs
        out_ptrs_0 = out_base_0 + l_offs
        out_ptrs_1 = out_base_1 + l_offs

        # === Main loop: full chunks ===
        for _chunk in range(num_full_chunks):
            # Load u, delta for both d-channels
            u_chunk_0 = tl.load(u_ptrs_0).to(tl.float32)
            u_chunk_1 = tl.load(u_ptrs_1).to(tl.float32)
            delta_chunk_0 = tl.load(delta_ptrs_0).to(tl.float32)
            delta_chunk_1 = tl.load(delta_ptrs_1).to(tl.float32)

            # Softplus for d0
            delta_chunk_0 = delta_chunk_0 + dbias_0
            delta_log2e_0 = delta_chunk_0 * LOG2E
            log2_sp_0 = tl.where(
                delta_chunk_0 <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e_0)),
                delta_log2e_0,
            )
            delta_sp_0 = log2_sp_0 * LN2
            sp_u_0 = delta_sp_0 * u_chunk_0

            # Softplus for d1
            delta_chunk_1 = delta_chunk_1 + dbias_1
            delta_log2e_1 = delta_chunk_1 * LOG2E
            log2_sp_1 = tl.where(
                delta_chunk_1 <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e_1)),
                delta_log2e_1,
            )
            delta_sp_1 = log2_sp_1 * LN2
            sp_u_1 = delta_sp_1 * u_chunk_1

            # Precompute D*u for output (keeps u out of live set during NB loop)
            du_0 = D_val_0 * u_chunk_0
            du_1 = D_val_1 * u_chunk_1

            y_acc_0 = tl.zeros([BLOCK_L], dtype=tl.float32)
            y_acc_1 = tl.zeros([BLOCK_L], dtype=tl.float32)

            B_chunk_base = B_base + (_chunk * BLOCK_L)
            C_chunk_base = C_base + (_chunk * BLOCK_L)

            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB
                n_abs = nb_range + nb_start

                # Load B, C once — shared across d0 and d1
                if EVEN_N:
                    B_nb = tl.load(
                        B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :]
                    ).to(tl.float32)
                    C_nb = tl.load(
                        C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :]
                    ).to(tl.float32)
                else:
                    n_valid = n_abs < dstate
                    B_nb = tl.load(
                        B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=n_valid[:, None], other=0.0
                    ).to(tl.float32)
                    C_nb = tl.load(
                        C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=n_valid[:, None], other=0.0
                    ).to(tl.float32)

                # --- d0: scan and carry ---
                if EVEN_N:
                    A_nb_0 = tl.load(A_ptr + d0 * stride_a_d + n_abs).to(tl.float32)
                else:
                    A_nb_0 = tl.load(A_ptr + d0 * stride_a_d + n_abs, mask=n_valid, other=0.0).to(tl.float32)

                deltaA_0 = tl.math.exp2(A_nb_0[:, None] * log2_sp_0[None, :])
                deltaBu_0 = sp_u_0[None, :] * B_nb

                if not EVEN_N:
                    deltaA_0 = tl.where(n_valid[:, None], deltaA_0, 1.0)
                    deltaBu_0 = tl.where(n_valid[:, None], deltaBu_0, 0.0)

                prefix_a_0, prefix_b_0 = tl.associative_scan(
                    (deltaA_0, deltaBu_0), axis=1, combine_fn=_scan_combine
                )

                row_mask = (nb_idx == _nb_i)[:, None]
                h_nb_0 = tl.sum(tl.where(row_mask, h_carry_2d_0, 0.0), axis=0)
                h_all_0 = prefix_a_0 * h_nb_0[:, None] + prefix_b_0
                new_carry_0 = tl.sum(tl.where(is_last[None, :], h_all_0, 0.0), axis=1)
                h_carry_2d_0 = tl.where(row_mask, new_carry_0[None, :], h_carry_2d_0)
                y_acc_0 += tl.sum(C_nb * h_all_0, axis=0)

                # --- d1: scan and carry (reuses B_nb, C_nb) ---
                if EVEN_N:
                    A_nb_1 = tl.load(A_ptr + d1 * stride_a_d + n_abs).to(tl.float32)
                else:
                    A_nb_1 = tl.load(A_ptr + d1 * stride_a_d + n_abs, mask=n_valid, other=0.0).to(tl.float32)

                deltaA_1 = tl.math.exp2(A_nb_1[:, None] * log2_sp_1[None, :])
                deltaBu_1 = sp_u_1[None, :] * B_nb

                if not EVEN_N:
                    deltaA_1 = tl.where(n_valid[:, None], deltaA_1, 1.0)
                    deltaBu_1 = tl.where(n_valid[:, None], deltaBu_1, 0.0)

                prefix_a_1, prefix_b_1 = tl.associative_scan(
                    (deltaA_1, deltaBu_1), axis=1, combine_fn=_scan_combine
                )

                h_nb_1 = tl.sum(tl.where(row_mask, h_carry_2d_1, 0.0), axis=0)
                h_all_1 = prefix_a_1 * h_nb_1[:, None] + prefix_b_1
                new_carry_1 = tl.sum(tl.where(is_last[None, :], h_all_1, 0.0), axis=1)
                h_carry_2d_1 = tl.where(row_mask, new_carry_1[None, :], h_carry_2d_1)
                y_acc_1 += tl.sum(C_nb * h_all_1, axis=0)

            # Output both d-channels
            z_chunk_0 = tl.load(z_ptrs_0).to(tl.float32)
            z_chunk_1 = tl.load(z_ptrs_1).to(tl.float32)
            y_acc_0 = y_acc_0 + du_0
            y_acc_1 = y_acc_1 + du_1
            out_0 = y_acc_0 * z_chunk_0 * tl.sigmoid(z_chunk_0)
            out_1 = y_acc_1 * z_chunk_1 * tl.sigmoid(z_chunk_1)
            tl.store(out_ptrs_0, out_0.to(tl.bfloat16))
            tl.store(out_ptrs_1, out_1.to(tl.bfloat16))

            u_ptrs_0 += adv
            u_ptrs_1 += adv
            delta_ptrs_0 += adv
            delta_ptrs_1 += adv
            z_ptrs_0 += adv
            z_ptrs_1 += adv
            out_ptrs_0 += adv
            out_ptrs_1 += adv

        # === Remainder chunk ===
        remainder = seqlen - num_full_chunks * BLOCK_L
        if remainder > 0:
            l_mask = l_offs < remainder

            u_chunk_0 = tl.load(u_ptrs_0, mask=l_mask, other=0.0).to(tl.float32)
            u_chunk_1 = tl.load(u_ptrs_1, mask=l_mask, other=0.0).to(tl.float32)
            delta_chunk_0 = tl.load(delta_ptrs_0, mask=l_mask, other=0.0).to(tl.float32)
            delta_chunk_1 = tl.load(delta_ptrs_1, mask=l_mask, other=0.0).to(tl.float32)

            delta_chunk_0 = delta_chunk_0 + dbias_0
            delta_log2e_0 = delta_chunk_0 * LOG2E
            log2_sp_0 = tl.where(
                delta_chunk_0 <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e_0)),
                delta_log2e_0,
            )
            delta_sp_0 = log2_sp_0 * LN2
            sp_u_0 = delta_sp_0 * u_chunk_0

            delta_chunk_1 = delta_chunk_1 + dbias_1
            delta_log2e_1 = delta_chunk_1 * LOG2E
            log2_sp_1 = tl.where(
                delta_chunk_1 <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e_1)),
                delta_log2e_1,
            )
            delta_sp_1 = log2_sp_1 * LN2
            sp_u_1 = delta_sp_1 * u_chunk_1

            du_0 = D_val_0 * u_chunk_0
            du_1 = D_val_1 * u_chunk_1

            y_acc_0 = tl.zeros([BLOCK_L], dtype=tl.float32)
            y_acc_1 = tl.zeros([BLOCK_L], dtype=tl.float32)

            B_chunk_base = B_base + (num_full_chunks * BLOCK_L)
            C_chunk_base = C_base + (num_full_chunks * BLOCK_L)

            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB
                n_abs = nb_range + nb_start

                if EVEN_N:
                    B_nb = tl.load(
                        B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=l_mask[None, :], other=0.0
                    ).to(tl.float32)
                    C_nb = tl.load(
                        C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=l_mask[None, :], other=0.0
                    ).to(tl.float32)
                else:
                    n_valid = n_abs < dstate
                    B_nb = tl.load(
                        B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=n_valid[:, None] & l_mask[None, :], other=0.0
                    ).to(tl.float32)
                    C_nb = tl.load(
                        C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                        mask=n_valid[:, None] & l_mask[None, :], other=0.0
                    ).to(tl.float32)

                # d0
                if EVEN_N:
                    A_nb_0 = tl.load(A_ptr + d0 * stride_a_d + n_abs).to(tl.float32)
                else:
                    A_nb_0 = tl.load(A_ptr + d0 * stride_a_d + n_abs, mask=n_valid, other=0.0).to(tl.float32)

                deltaA_0 = tl.math.exp2(A_nb_0[:, None] * log2_sp_0[None, :])
                deltaBu_0 = sp_u_0[None, :] * B_nb
                if EVEN_N:
                    deltaA_0 = tl.where(l_mask[None, :], deltaA_0, 1.0)
                    deltaBu_0 = tl.where(l_mask[None, :], deltaBu_0, 0.0)
                else:
                    deltaA_0 = tl.where(n_valid[:, None] & l_mask[None, :], deltaA_0, 1.0)
                    deltaBu_0 = tl.where(n_valid[:, None] & l_mask[None, :], deltaBu_0, 0.0)

                prefix_a_0, prefix_b_0 = tl.associative_scan(
                    (deltaA_0, deltaBu_0), axis=1, combine_fn=_scan_combine
                )
                row_mask = (nb_idx == _nb_i)[:, None]
                h_nb_0 = tl.sum(tl.where(row_mask, h_carry_2d_0, 0.0), axis=0)
                h_all_0 = prefix_a_0 * h_nb_0[:, None] + prefix_b_0
                new_carry_0 = tl.sum(tl.where(is_last[None, :], h_all_0, 0.0), axis=1)
                h_carry_2d_0 = tl.where(row_mask, new_carry_0[None, :], h_carry_2d_0)
                y_acc_0 += tl.sum(C_nb * h_all_0, axis=0)

                # d1
                if EVEN_N:
                    A_nb_1 = tl.load(A_ptr + d1 * stride_a_d + n_abs).to(tl.float32)
                else:
                    A_nb_1 = tl.load(A_ptr + d1 * stride_a_d + n_abs, mask=n_valid, other=0.0).to(tl.float32)

                deltaA_1 = tl.math.exp2(A_nb_1[:, None] * log2_sp_1[None, :])
                deltaBu_1 = sp_u_1[None, :] * B_nb
                if EVEN_N:
                    deltaA_1 = tl.where(l_mask[None, :], deltaA_1, 1.0)
                    deltaBu_1 = tl.where(l_mask[None, :], deltaBu_1, 0.0)
                else:
                    deltaA_1 = tl.where(n_valid[:, None] & l_mask[None, :], deltaA_1, 1.0)
                    deltaBu_1 = tl.where(n_valid[:, None] & l_mask[None, :], deltaBu_1, 0.0)

                prefix_a_1, prefix_b_1 = tl.associative_scan(
                    (deltaA_1, deltaBu_1), axis=1, combine_fn=_scan_combine
                )
                h_nb_1 = tl.sum(tl.where(row_mask, h_carry_2d_1, 0.0), axis=0)
                h_all_1 = prefix_a_1 * h_nb_1[:, None] + prefix_b_1
                new_carry_1 = tl.sum(tl.where(is_last[None, :], h_all_1, 0.0), axis=1)
                h_carry_2d_1 = tl.where(row_mask, new_carry_1[None, :], h_carry_2d_1)
                y_acc_1 += tl.sum(C_nb * h_all_1, axis=0)

            z_chunk_0 = tl.load(z_ptrs_0, mask=l_mask, other=0.0).to(tl.float32)
            z_chunk_1 = tl.load(z_ptrs_1, mask=l_mask, other=0.0).to(tl.float32)
            y_acc_0 = y_acc_0 + du_0
            y_acc_1 = y_acc_1 + du_1
            out_0 = y_acc_0 * z_chunk_0 * tl.sigmoid(z_chunk_0)
            out_1 = y_acc_1 * z_chunk_1 * tl.sigmoid(z_chunk_1)
            tl.store(out_ptrs_0, out_0.to(tl.bfloat16), mask=l_mask)
            tl.store(out_ptrs_1, out_1.to(tl.bfloat16), mask=l_mask)


# ============================================================
# Large-N kernel: dstate >= 32, dstate is power of 2
# EVEN_N (no n_mask) + scratch-buffer carry (no sel-matrix)
# ============================================================

def _configs_large():
    configs = []
    for nb in [32, 64, 128]:
        for block_l in [16, 32, 64, 128]:
            configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb},
                                        num_warps=1, num_stages=1))
    for nb in [2, 4, 8, 16]:
        for block_l in [16, 32, 64, 128, 256, 512]:
            for nw in [1, 2]:
                configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb},
                                            num_warps=nw, num_stages=1))
    return configs


def _prune_large(configs, named_args, **kwargs):
    BLOCK_N = named_args.get('BLOCK_N') or kwargs.get('BLOCK_N')
    if BLOCK_N is None:
        return configs
    pruned = []
    for c in configs:
        nb = c.kwargs['NB']
        if nb == BLOCK_N:
            pruned.append(c)
        elif nb < BLOCK_N and BLOCK_N // nb <= 16:
            pruned.append(c)
    return pruned


@triton.autotune(
    configs=_configs_large(),
    key=['batch', 'dim', 'seqlen', 'dstate'],
    prune_configs_by={'early_config_prune': _prune_large},
)
@triton.jit
def _selective_scan_fwd_large_n(
    u_ptr, delta_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, delta_bias_ptr, out_ptr,
    scratch_ptr,
    batch, dim, seqlen, dstate,
    BLOCK_N: tl.constexpr,
    BLOCK_L: tl.constexpr,
    NB: tl.constexpr,
):
    stride_bdl_b = dim * seqlen
    stride_bdl_d = seqlen
    stride_bnl_b = dstate * seqlen
    stride_bnl_n = seqlen
    stride_a_d = dstate

    pid = tl.program_id(0)
    b = pid // dim
    d = pid % dim

    D_val = tl.load(D_ptr + d).to(tl.float32)
    dbias = tl.load(delta_bias_ptr + d).to(tl.float32)

    u_base = u_ptr + b * stride_bdl_b + d * stride_bdl_d
    delta_base = delta_ptr + b * stride_bdl_b + d * stride_bdl_d
    z_base = z_ptr + b * stride_bdl_b + d * stride_bdl_d
    out_base = out_ptr + b * stride_bdl_b + d * stride_bdl_d
    B_base = B_ptr + b * stride_bnl_b
    C_base = C_ptr + b * stride_bnl_b

    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453

    l_offs = tl.arange(0, BLOCK_L)
    u_ptrs = u_base + l_offs
    delta_ptrs = delta_base + l_offs
    z_ptrs = z_base + l_offs
    out_ptrs = out_base + l_offs

    adv = BLOCK_L
    is_last = (l_offs == (BLOCK_L - 1))

    num_full_chunks = seqlen // BLOCK_L

    if NB == BLOCK_N:
        n_idx = tl.arange(0, BLOCK_N)
        A_n = tl.load(A_ptr + d * stride_a_d + n_idx).to(tl.float32)
        h_carry = tl.zeros([BLOCK_N], dtype=tl.float32)

        B_ptrs = B_base + n_idx[:, None] * stride_bnl_n + l_offs[None, :]
        C_ptrs = C_base + n_idx[:, None] * stride_bnl_n + l_offs[None, :]

        for _chunk in range(num_full_chunks):
            u_chunk = tl.load(u_ptrs).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs).to(tl.float32)
            z_chunk = tl.load(z_ptrs).to(tl.float32)
            B_chunk = tl.load(B_ptrs).to(tl.float32)
            C_chunk = tl.load(C_ptrs).to(tl.float32)

            delta_chunk = delta_chunk + dbias
            delta_log2e = delta_chunk * LOG2E
            log2_sp = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e)),
                delta_log2e,
            )
            deltaA = tl.math.exp2(A_n[:, None] * log2_sp[None, :])
            delta_sp = log2_sp * LN2
            sp_u = delta_sp * u_chunk
            deltaBu = sp_u[None, :] * B_chunk

            prefix_a, prefix_b = tl.associative_scan(
                (deltaA, deltaBu), axis=1, combine_fn=_scan_combine
            )
            h_all = prefix_a * h_carry[:, None] + prefix_b
            h_carry = tl.sum(tl.where(is_last[None, :], h_all, 0.0), axis=1)

            y = tl.sum(C_chunk * h_all, axis=0)
            y = y + D_val * u_chunk
            out_chunk = y * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16))

            u_ptrs += adv
            delta_ptrs += adv
            z_ptrs += adv
            out_ptrs += adv
            B_ptrs += adv
            C_ptrs += adv

        remainder = seqlen - num_full_chunks * BLOCK_L
        if remainder > 0:
            l_mask = l_offs < remainder
            u_chunk = tl.load(u_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            z_chunk = tl.load(z_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            B_chunk = tl.load(B_ptrs, mask=l_mask[None, :], other=0.0).to(tl.float32)
            C_chunk = tl.load(C_ptrs, mask=l_mask[None, :], other=0.0).to(tl.float32)

            delta_chunk = delta_chunk + dbias
            delta_log2e = delta_chunk * LOG2E
            log2_sp = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e)),
                delta_log2e,
            )
            deltaA = tl.math.exp2(A_n[:, None] * log2_sp[None, :])
            delta_sp = log2_sp * LN2
            sp_u = delta_sp * u_chunk
            deltaBu = sp_u[None, :] * B_chunk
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
        nb_range = tl.arange(0, NB)
        A_base_ptr = A_ptr + d * stride_a_d
        NUM_N_BLOCKS: tl.constexpr = BLOCK_N // NB

        scratch_base = scratch_ptr + pid * BLOCK_N
        n_init = tl.arange(0, BLOCK_N)
        tl.store(scratch_base + n_init, tl.zeros([BLOCK_N], dtype=tl.float32))

        for _chunk in range(num_full_chunks):
            u_chunk = tl.load(u_ptrs).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs).to(tl.float32)
            z_chunk = tl.load(z_ptrs).to(tl.float32)

            delta_chunk = delta_chunk + dbias
            delta_log2e = delta_chunk * LOG2E
            log2_sp = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e)),
                delta_log2e,
            )
            delta_sp = log2_sp * LN2
            sp_u = delta_sp * u_chunk

            y_acc = tl.zeros([BLOCK_L], dtype=tl.float32)
            B_chunk_base = B_base + (_chunk * BLOCK_L)
            C_chunk_base = C_base + (_chunk * BLOCK_L)

            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB
                n_abs = nb_range + nb_start

                A_nb = tl.load(A_base_ptr + n_abs).to(tl.float32)
                B_nb = tl.load(
                    B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :]
                ).to(tl.float32)
                C_nb = tl.load(
                    C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :]
                ).to(tl.float32)

                deltaA_nb = tl.math.exp2(A_nb[:, None] * log2_sp[None, :])
                deltaBu_nb = sp_u[None, :] * B_nb

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                h_nb = tl.load(scratch_base + n_abs)
                h_all = prefix_a * h_nb[:, None] + prefix_b
                new_carry_nb = tl.sum(tl.where(is_last[None, :], h_all, 0.0), axis=1)
                tl.store(scratch_base + n_abs, new_carry_nb)
                y_acc += tl.sum(C_nb * h_all, axis=0)

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16))

            u_ptrs += adv
            delta_ptrs += adv
            z_ptrs += adv
            out_ptrs += adv

        remainder = seqlen - num_full_chunks * BLOCK_L
        if remainder > 0:
            l_mask = l_offs < remainder

            u_chunk = tl.load(u_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs, mask=l_mask, other=0.0).to(tl.float32)
            z_chunk = tl.load(z_ptrs, mask=l_mask, other=0.0).to(tl.float32)

            delta_chunk = delta_chunk + dbias
            delta_log2e = delta_chunk * LOG2E
            log2_sp = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e)),
                delta_log2e,
            )
            delta_sp = log2_sp * LN2
            sp_u = delta_sp * u_chunk

            y_acc = tl.zeros([BLOCK_L], dtype=tl.float32)
            B_chunk_base = B_base + (num_full_chunks * BLOCK_L)
            C_chunk_base = C_base + (num_full_chunks * BLOCK_L)

            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB
                n_abs = nb_range + nb_start

                A_nb = tl.load(A_base_ptr + n_abs).to(tl.float32)
                B_nb = tl.load(
                    B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                    mask=l_mask[None, :], other=0.0
                ).to(tl.float32)
                C_nb = tl.load(
                    C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                    mask=l_mask[None, :], other=0.0
                ).to(tl.float32)

                deltaA_nb = tl.math.exp2(A_nb[:, None] * log2_sp[None, :])
                deltaBu_nb = sp_u[None, :] * B_nb
                deltaA_nb = tl.where(l_mask[None, :], deltaA_nb, 1.0)
                deltaBu_nb = tl.where(l_mask[None, :], deltaBu_nb, 0.0)

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                h_nb = tl.load(scratch_base + n_abs)
                h_all = prefix_a * h_nb[:, None] + prefix_b
                new_carry_nb = tl.sum(tl.where(is_last[None, :], h_all, 0.0), axis=1)
                tl.store(scratch_base + n_abs, new_carry_nb)
                y_acc += tl.sum(C_nb * h_all, axis=0)

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16), mask=l_mask)


# --- Config caches for direct JIT launch ---
_config_cache_small = {}
_config_cache_large = {}


def selective_scan_fn(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Triton selective scan forward — split kernel dispatch.

    dstate < 32: small-N kernel with optional BLOCK_D=2 for B/C sharing.
    dstate >= 32 and power of 2: large-N kernel (EVEN_N + scratch carry).

    All tensors must be contiguous.
    """
    batch, dim, seqlen = u.shape
    dstate = A.shape[1]
    BLOCK_N = triton.next_power_of_2(dstate)

    assert u.is_contiguous(), "u must be contiguous"
    assert delta.is_contiguous(), "delta must be contiguous"
    assert A.is_contiguous(), "A must be contiguous"
    assert B_mat.is_contiguous(), "B_mat must be contiguous"
    assert C.is_contiguous(), "C must be contiguous"
    assert z.is_contiguous(), "z must be contiguous"

    out = torch.empty_like(u)
    cache_key = (batch, dim, seqlen, dstate)

    use_large = dstate >= 32 and (dstate & (dstate - 1)) == 0

    if use_large:
        scratch = torch.empty(batch * dim * BLOCK_N, dtype=torch.float32, device=u.device)
        grid = (batch * dim,)

        if cache_key in _config_cache_large:
            config_kwargs, nw, ns = _config_cache_large[cache_key]
            _selective_scan_fwd_large_n.fn[grid](
                u, delta, A, B_mat, C, D_vec, z, delta_bias, out,
                scratch,
                batch, dim, seqlen, dstate,
                BLOCK_N=BLOCK_N,
                num_warps=nw,
                num_stages=ns,
                **config_kwargs,
            )
        else:
            _selective_scan_fwd_large_n[grid](
                u, delta, A, B_mat, C, D_vec, z, delta_bias, out,
                scratch,
                batch, dim, seqlen, dstate,
                BLOCK_N=BLOCK_N,
            )
            try:
                best = _selective_scan_fwd_large_n.cache.get(cache_key)
                if best is None:
                    best = getattr(_selective_scan_fwd_large_n, 'best_config', None)
                if best is not None:
                    _config_cache_large[cache_key] = (
                        dict(best.kwargs),
                        best.num_warps,
                        best.num_stages,
                    )
            except (AttributeError, TypeError):
                pass
    else:
        EVEN_N = (dstate == BLOCK_N)

        if cache_key in _config_cache_small:
            config_kwargs, nw, ns = _config_cache_small[cache_key]
            bd = config_kwargs.get('BLOCK_D', 1)
            if bd > 1:
                grid = (batch * (dim // bd),)
            else:
                grid = (batch * dim,)
            _selective_scan_fwd_small.fn[grid](
                u, delta, A, B_mat, C, D_vec, z, delta_bias, out,
                batch, dim, seqlen, dstate,
                BLOCK_N=BLOCK_N,
                EVEN_N=EVEN_N,
                num_warps=nw,
                num_stages=ns,
                **config_kwargs,
            )
        else:
            # Autotuned path: grid depends on BLOCK_D in the config
            def _grid(meta):
                bd = meta.get('BLOCK_D', 1)
                if bd > 1:
                    return (batch * (dim // bd),)
                return (batch * dim,)

            _selective_scan_fwd_small[_grid](
                u, delta, A, B_mat, C, D_vec, z, delta_bias, out,
                batch, dim, seqlen, dstate,
                BLOCK_N=BLOCK_N,
                EVEN_N=EVEN_N,
            )
            try:
                best = _selective_scan_fwd_small.cache.get(cache_key)
                if best is None:
                    best = getattr(_selective_scan_fwd_small, 'best_config', None)
                if best is not None:
                    _config_cache_small[cache_key] = (
                        dict(best.kwargs),
                        best.num_warps,
                        best.num_stages,
                    )
            except (AttributeError, TypeError):
                pass

    return out
