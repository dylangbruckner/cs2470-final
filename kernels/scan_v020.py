"""scan_v020: Conditional scratch buffer — scratch for BLOCK_N>=32, sel-matrix for BLOCK_N<32.

Experiment e021 — STATE.md next-step #1 (conditional scratch).
Hypothesis: e020 showed scratch buffer carry helps N>=32 (+10-32%) but hurts N=16
  (-2 to -17%) because sel-matrix cost scales with BLOCK_N while scratch cost is constant.
  Use constexpr branch: scratch when BLOCK_N>=32, sel-matrix when BLOCK_N<32.
  Captures N>=32 gains without N=16 regressions.

Parent: scan_v016.py (e017)
Prior: e020 (scratch for all, rejected: N=16 regression)
Diff: NB-blocked path branches on BLOCK_N>=32 (constexpr). Wrapper allocates scratch
      only when dstate>16. v007 fallback and BLOCK_N<32 sel-matrix paths identical to v016.
Expected: N>=32 shapes improve like e020. N=16 shapes identical to e017.
          Geomean ~1.052x (+1.9% over e017, borderline 2% noise).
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
    # NB < BLOCK_N configs: smaller scan state, larger BLOCK_L
    for nb in [2, 4, 8]:
        for block_l in [128, 256, 512]:
            for nw in [1, 2]:
                configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb},
                                            num_warps=nw, num_stages=1))
    return configs


def _prune(configs, named_args, **kwargs):
    """Keep NB == BLOCK_N (v007 fallback) or NB < BLOCK_N with BLOCK_N/NB <= 16."""
    BLOCK_N = named_args.get('BLOCK_N') or kwargs.get('BLOCK_N')
    if BLOCK_N is None:
        return configs  # can't prune without BLOCK_N
    pruned = []
    for c in configs:
        nb = c.kwargs['NB']
        if nb == BLOCK_N:
            pruned.append(c)
        elif nb < BLOCK_N and BLOCK_N // nb <= 16:
            pruned.append(c)
    return pruned


@triton.autotune(
    configs=_configs(),
    key=['batch', 'dim', 'seqlen', 'dstate'],
    prune_configs_by={'early_config_prune': _prune},
)
@triton.jit
def _selective_scan_fwd_v020(
    # Pointers
    u_ptr, delta_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, delta_bias_ptr, out_ptr,
    scratch_ptr,  # scratch for carry state; only accessed when BLOCK_N >= 32 and NB < BLOCK_N
    # Dimensions — strides computed from these assuming contiguous layout
    batch, dim, seqlen, dstate,
    # Constexpr block sizes
    BLOCK_N: tl.constexpr,
    BLOCK_L: tl.constexpr,
    NB: tl.constexpr,
):
    # ---- Compute strides from dims (all tensors contiguous) ----
    stride_bdl_b = dim * seqlen
    stride_bdl_d = seqlen
    stride_bnl_b = dstate * seqlen
    stride_bnl_n = seqlen
    stride_a_d = dstate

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
    last_mask = (l_offs == (BLOCK_L - 1)).to(tl.float32)

    num_full_chunks = seqlen // BLOCK_L

    if NB == BLOCK_N:
        # ========== v007 fallback: exact copy from v016 ==========
        n_idx = tl.arange(0, BLOCK_N)
        n_mask = n_idx < dstate

        A_n = tl.load(
            A_ptr + d * stride_a_d + n_idx,
            mask=n_mask, other=0.0
        ).to(tl.float32)

        B_ptrs = B_base + n_idx[:, None] * stride_bnl_n + l_offs[None, :]
        C_ptrs = C_base + n_idx[:, None] * stride_bnl_n + l_offs[None, :]

        for _chunk in range(num_full_chunks):
            u_chunk = tl.load(u_ptrs).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs).to(tl.float32)
            z_chunk = tl.load(z_ptrs).to(tl.float32)
            B_chunk = tl.load(B_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            C_chunk = tl.load(C_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)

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

    elif BLOCK_N >= 32:
        # ========== NB-blocked with SCRATCH BUFFER carry (BLOCK_N >= 32) ==========
        # Scratch is cheaper than sel-matrix when BLOCK_N is large
        nb_range = tl.arange(0, NB)
        A_base_ptr = A_ptr + d * stride_a_d
        NUM_N_BLOCKS: tl.constexpr = BLOCK_N // NB

        scratch_base = scratch_ptr + pid * BLOCK_N
        # Zero carry in scratch
        n_init = tl.arange(0, BLOCK_N)
        tl.store(scratch_base + n_init, tl.zeros([BLOCK_N], dtype=tl.float32))

        for _chunk in range(num_full_chunks):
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

            B_chunk_base = B_base + (_chunk * BLOCK_L)
            C_chunk_base = C_base + (_chunk * BLOCK_L)

            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB
                n_abs = nb_range + nb_start
                n_valid = n_abs < dstate

                A_nb = tl.load(
                    A_base_ptr + n_abs,
                    mask=n_valid, other=0.0
                ).to(tl.float32)

                B_nb = tl.load(
                    B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                    mask=n_valid[:, None], other=0.0
                ).to(tl.float32)
                C_nb = tl.load(
                    C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                    mask=n_valid[:, None], other=0.0
                ).to(tl.float32)

                deltaA_nb = tl.math.exp2(A_nb[:, None] * delta_chunk[None, :] * LOG2E)
                deltaBu_nb = delta_chunk[None, :] * B_nb * u_chunk[None, :]

                deltaA_nb = tl.where(n_valid[:, None], deltaA_nb, 1.0)
                deltaBu_nb = tl.where(n_valid[:, None], deltaBu_nb, 0.0)

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                # Load carry from scratch buffer
                h_nb = tl.load(scratch_base + n_abs, mask=n_valid, other=0.0)

                h_all = prefix_a * h_nb[:, None] + prefix_b

                new_carry_nb = tl.sum(h_all * last_mask[None, :], axis=1)

                # Store carry back to scratch buffer
                tl.store(scratch_base + n_abs, new_carry_nb, mask=n_valid)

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
            delta_chunk = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_chunk * LOG2E)) * LN2,
                delta_chunk,
            )

            y_acc = tl.zeros([BLOCK_L], dtype=tl.float32)

            B_chunk_base = B_base + (num_full_chunks * BLOCK_L)
            C_chunk_base = C_base + (num_full_chunks * BLOCK_L)

            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB
                n_abs = nb_range + nb_start
                n_valid = n_abs < dstate

                A_nb = tl.load(
                    A_base_ptr + n_abs,
                    mask=n_valid, other=0.0
                ).to(tl.float32)

                B_nb = tl.load(
                    B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                    mask=n_valid[:, None] & l_mask[None, :], other=0.0
                ).to(tl.float32)
                C_nb = tl.load(
                    C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                    mask=n_valid[:, None] & l_mask[None, :], other=0.0
                ).to(tl.float32)

                deltaA_nb = tl.math.exp2(A_nb[:, None] * delta_chunk[None, :] * LOG2E)
                deltaBu_nb = delta_chunk[None, :] * B_nb * u_chunk[None, :]

                deltaA_nb = tl.where(n_valid[:, None] & l_mask[None, :], deltaA_nb, 1.0)
                deltaBu_nb = tl.where(n_valid[:, None] & l_mask[None, :], deltaBu_nb, 0.0)

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                h_nb = tl.load(scratch_base + n_abs, mask=n_valid, other=0.0)
                h_all = prefix_a * h_nb[:, None] + prefix_b
                new_carry_nb = tl.sum(h_all * last_mask[None, :], axis=1)

                tl.store(scratch_base + n_abs, new_carry_nb, mask=n_valid)

                y_acc += tl.sum(C_nb * h_all, axis=0)

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16), mask=l_mask)

    else:
        # ========== NB-blocked with SEL-MATRIX carry (BLOCK_N < 32) ==========
        # Sel-matrix is cheap for small BLOCK_N; identical to v016
        n_full = tl.arange(0, BLOCK_N)
        nb_range = tl.arange(0, NB)
        A_base_ptr = A_ptr + d * stride_a_d
        NUM_N_BLOCKS: tl.constexpr = BLOCK_N // NB

        for _chunk in range(num_full_chunks):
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

            B_chunk_base = B_base + (_chunk * BLOCK_L)
            C_chunk_base = C_base + (_chunk * BLOCK_L)

            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB
                n_abs = nb_range + nb_start
                n_valid = n_abs < dstate

                A_nb = tl.load(
                    A_base_ptr + n_abs,
                    mask=n_valid, other=0.0
                ).to(tl.float32)

                B_nb = tl.load(
                    B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                    mask=n_valid[:, None], other=0.0
                ).to(tl.float32)
                C_nb = tl.load(
                    C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                    mask=n_valid[:, None], other=0.0
                ).to(tl.float32)

                deltaA_nb = tl.math.exp2(A_nb[:, None] * delta_chunk[None, :] * LOG2E)
                deltaBu_nb = delta_chunk[None, :] * B_nb * u_chunk[None, :]

                deltaA_nb = tl.where(n_valid[:, None], deltaA_nb, 1.0)
                deltaBu_nb = tl.where(n_valid[:, None], deltaBu_nb, 0.0)

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                # Gather carry via sel-matrix
                sel = (n_full[None, :] == n_abs[:, None])
                h_nb = tl.sum(tl.where(sel, h_carry[None, :], 0.0), axis=1)

                h_all = prefix_a * h_nb[:, None] + prefix_b

                new_carry_nb = tl.sum(h_all * last_mask[None, :], axis=1)

                # Scatter carry via sel-matrix
                scatter_sel = (n_full[:, None] == n_abs[None, :])
                h_update = tl.sum(tl.where(scatter_sel, new_carry_nb[None, :], 0.0), axis=1)
                is_updated = tl.sum(scatter_sel.to(tl.float32), axis=1) > 0
                h_carry = tl.where(is_updated, h_update, h_carry)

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
            delta_chunk = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_chunk * LOG2E)) * LN2,
                delta_chunk,
            )

            y_acc = tl.zeros([BLOCK_L], dtype=tl.float32)

            B_chunk_base = B_base + (num_full_chunks * BLOCK_L)
            C_chunk_base = C_base + (num_full_chunks * BLOCK_L)

            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB
                n_abs = nb_range + nb_start
                n_valid = n_abs < dstate

                A_nb = tl.load(
                    A_base_ptr + n_abs,
                    mask=n_valid, other=0.0
                ).to(tl.float32)

                B_nb = tl.load(
                    B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
                    mask=n_valid[:, None] & l_mask[None, :], other=0.0
                ).to(tl.float32)
                C_nb = tl.load(
                    C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :],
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


# --- Config cache for direct JIT launch (bypasses autotuner dispatch) ---
_config_cache = {}


def selective_scan_fn(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Triton selective scan forward with conditional scratch buffer.

    All tensors must be contiguous. Strides computed in-kernel from dims.
    After first call per shape, autotuner config is cached for direct launch.

    Args:
        u: (B, D, L) bf16, contiguous
        delta: (B, D, L) bf16, contiguous
        A: (D, N) fp32, contiguous
        B_mat: (B, N, L) bf16, contiguous
        C: (B, N, L) bf16, contiguous
        D_vec: (D,) fp32
        z: (B, D, L) bf16, contiguous
        delta_bias: (D,) fp32

    Returns:
        out: (B, D, L) bf16
    """
    batch, dim, seqlen = u.shape
    dstate = A.shape[1]
    BLOCK_N = triton.next_power_of_2(dstate)

    # Assert contiguity instead of calling .contiguous() (saves ~6 us)
    assert u.is_contiguous(), "u must be contiguous"
    assert delta.is_contiguous(), "delta must be contiguous"
    assert A.is_contiguous(), "A must be contiguous"
    assert B_mat.is_contiguous(), "B_mat must be contiguous"
    assert C.is_contiguous(), "C must be contiguous"
    assert z.is_contiguous(), "z must be contiguous"

    out = torch.empty_like(u)

    # Allocate scratch only when BLOCK_N >= 32 (scratch path used)
    if BLOCK_N >= 32:
        scratch = torch.empty(batch * dim * BLOCK_N, dtype=torch.float32, device=u.device)
    else:
        scratch = u.new_empty(0, dtype=torch.float32)  # never accessed in kernel

    grid = (batch * dim,)

    cache_key = (batch, dim, seqlen, dstate)

    if cache_key in _config_cache:
        config_kwargs, nw, ns = _config_cache[cache_key]
        _selective_scan_fwd_v020.fn[grid](
            u, delta, A, B_mat, C, D_vec, z, delta_bias, out,
            scratch,
            batch, dim, seqlen, dstate,
            BLOCK_N=BLOCK_N,
            num_warps=nw,
            num_stages=ns,
            **config_kwargs,
        )
    else:
        _selective_scan_fwd_v020[grid](
            u, delta, A, B_mat, C, D_vec, z, delta_bias, out,
            scratch,
            batch, dim, seqlen, dstate,
            BLOCK_N=BLOCK_N,
        )
        try:
            best = _selective_scan_fwd_v020.cache.get(cache_key)
            if best is None:
                best = getattr(_selective_scan_fwd_v020, 'best_config', None)
            if best is not None:
                _config_cache[cache_key] = (
                    dict(best.kwargs),
                    best.num_warps,
                    best.num_stages,
                )
        except (AttributeError, TypeError):
            pass

    return out
