"""scan_v033: 1D scan per N-state to eliminate shared memory bank conflicts.

Experiment e036 — Ideas queue #2 (scan layout rewrite).
Hypothesis: The 2D associative_scan on [N, BL] axis=1 uses shared memory with
  4.9-way bank conflicts and 16% uncoalesced accesses (e034 profile). Replacing
  with N independent 1D associative_scan calls on [BL] axis=0 forces Triton to
  use warp shuffles instead of shared memory. Expected: SHFL 1.88 to ~0.08/elem,
  eliminate bank conflicts and uncoalesced accesses, net ~4 inst/elem reduction.

  Applied to NB==BLOCK_N path of small-N kernel only (hot path at N=16 on A10G).
  NB-blocked path and large-N kernel unchanged (they already iterate over N-blocks).

Parent: scan_v031.py (e034)
Prior: none (first scan layout change).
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
# Small-N kernel: byte-identical to v016 (handles dstate < 32)
# ============================================================

def _configs_small():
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


def _prune_small(configs, named_args, **kwargs):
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
    configs=_configs_small(),
    key=['batch', 'dim', 'seqlen', 'dstate'],
    prune_configs_by={'early_config_prune': _prune_small},
)
@triton.jit
def _selective_scan_fwd_small(
    # Pointers (9 args instead of 9 + 20 strides)
    u_ptr, delta_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, delta_bias_ptr, out_ptr,
    # Dimensions — strides computed from these assuming contiguous layout
    batch, dim, seqlen, dstate,
    # Constexpr block sizes
    BLOCK_N: tl.constexpr,
    BLOCK_L: tl.constexpr,
    NB: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    # ---- Compute strides from dims (all tensors contiguous) ----
    # u, delta, z, out: (B, D, L) contiguous
    stride_bdl_b = dim * seqlen
    stride_bdl_d = seqlen
    # stride_l = 1 (implicit in pointer arithmetic)

    # B, C: (B, N, L) contiguous where N = dstate
    stride_bnl_b = dstate * seqlen
    stride_bnl_n = seqlen
    # stride_l = 1

    # A: (D, N) contiguous where N = dstate
    stride_a_d = dstate
    # stride_n = 1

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

    # Precompute pointer blocks — hoisted out of loop
    # stride_l = 1 for all contiguous tensors
    l_offs = tl.arange(0, BLOCK_L)  # [BLOCK_L]
    u_ptrs = u_base + l_offs
    delta_ptrs = delta_base + l_offs
    z_ptrs = z_base + l_offs
    out_ptrs = out_base + l_offs

    # Strides to advance pointer blocks by one BLOCK_L chunk
    # (stride_l=1, so advance = BLOCK_L)
    adv = BLOCK_L  # same for all contiguous BDL tensors

    # Carry extraction mask (constexpr — compiler hoists)
    last_mask = (l_offs == (BLOCK_L - 1)).to(tl.float32)  # [BLOCK_L]

    num_full_chunks = seqlen // BLOCK_L

    if NB == BLOCK_N:
        # ========== 1D scan per N-state (eliminates shared memory bank conflicts) ==========
        # Instead of one 2D scan on [N, BL] axis=1 (uses shared memory with 4.9x
        # bank conflicts), do N independent 1D scans on [BL] (uses warp shuffles only).
        n_idx = tl.arange(0, BLOCK_N)  # [BLOCK_N]

        if EVEN_N:
            A_n = tl.load(A_ptr + d * stride_a_d + n_idx).to(tl.float32)
        else:
            n_mask = n_idx < dstate
            A_n = tl.load(
                A_ptr + d * stride_a_d + n_idx,
                mask=n_mask, other=0.0
            ).to(tl.float32)

        # === Main loop: full chunks ===
        for _chunk in range(num_full_chunks):
            u_chunk = tl.load(u_ptrs).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs).to(tl.float32)
            z_chunk = tl.load(z_ptrs).to(tl.float32)

            # Softplus in log2 domain
            delta_chunk = delta_chunk + dbias
            delta_log2e = delta_chunk * LOG2E
            log2_sp = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e)),
                delta_log2e,
            )
            delta_sp = log2_sp * LN2
            sp_u = delta_sp * u_chunk  # [BL] strength reduction

            y_acc = tl.zeros([BLOCK_L], dtype=tl.float32)
            chunk_B_base = B_base + (_chunk * BLOCK_L)
            chunk_C_base = C_base + (_chunk * BLOCK_L)

            # N-loop: 1D scan per state, compiler unrolls
            for _n in range(BLOCK_N):
                if EVEN_N or _n < dstate:
                    # Extract A[d, _n] from preloaded vector
                    n_eq = (n_idx == _n).to(tl.float32)  # constexpr one-hot
                    A_val = tl.sum(A_n * n_eq)  # scalar

                    # Load B[_n, :] and C[_n, :] for this chunk
                    B_row = tl.load(chunk_B_base + _n * stride_bnl_n + l_offs).to(tl.float32)
                    C_row = tl.load(chunk_C_base + _n * stride_bnl_n + l_offs).to(tl.float32)

                    # Compute scan inputs for this N-state: all [BL] vectors
                    dA = tl.math.exp2(A_val * log2_sp)   # [BL]
                    dBu = sp_u * B_row                    # [BL]

                    # 1D scan along L — uses warp shuffles, no shared memory
                    pa, pb = tl.associative_scan(
                        (dA, dBu), axis=0, combine_fn=_scan_combine
                    )

                    # Extract carry for this N-state
                    h_n = tl.sum(h_carry * n_eq)  # scalar

                    # Apply carry from previous chunk
                    h_all_n = pa * h_n + pb  # [BL]

                    # Update carry (last element of this chunk)
                    new_h_n = tl.sum(h_all_n * last_mask)  # scalar
                    h_carry = tl.where(n_idx == _n, new_h_n, h_carry)

                    # Accumulate y contribution
                    y_acc += C_row * h_all_n

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16))

            u_ptrs += adv
            delta_ptrs += adv
            z_ptrs += adv
            out_ptrs += adv

        # === Remainder chunk (if seqlen % BLOCK_L != 0) — with masks ===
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
            rem_B_base = B_base + (num_full_chunks * BLOCK_L)
            rem_C_base = C_base + (num_full_chunks * BLOCK_L)

            for _n in range(BLOCK_N):
                if EVEN_N or _n < dstate:
                    n_eq = (n_idx == _n).to(tl.float32)
                    A_val = tl.sum(A_n * n_eq)

                    B_row = tl.load(
                        rem_B_base + _n * stride_bnl_n + l_offs,
                        mask=l_mask, other=0.0
                    ).to(tl.float32)
                    C_row = tl.load(
                        rem_C_base + _n * stride_bnl_n + l_offs,
                        mask=l_mask, other=0.0
                    ).to(tl.float32)

                    dA = tl.math.exp2(A_val * log2_sp)
                    dBu = sp_u * B_row
                    dA = tl.where(l_mask, dA, 1.0)
                    dBu = tl.where(l_mask, dBu, 0.0)

                    pa, pb = tl.associative_scan(
                        (dA, dBu), axis=0, combine_fn=_scan_combine
                    )

                    h_n = tl.sum(h_carry * n_eq)
                    h_all_n = pa * h_n + pb
                    new_h_n = tl.sum(h_all_n * last_mask)
                    h_carry = tl.where(n_idx == _n, new_h_n, h_carry)

                    y_acc += C_row * h_all_n

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16), mask=l_mask)

    else:
        # ========== NB-blocked path: 2D carry with row-masked gather/scatter ==========
        # Uses [NUM_N_BLOCKS, NB] carry tensor instead of [BLOCK_N] with sel-matrix.
        # Row mask [NUM_N_BLOCKS, 1] is cheaper than sel-matrix [NB, BLOCK_N]:
        #   gather: NUM_N_BLOCKS*NB ops vs NB*BLOCK_N ops
        #   scatter: NUM_N_BLOCKS*NB ops vs BLOCK_N*NB + is_updated + where
        nb_range = tl.arange(0, NB)       # [NB]
        A_base_ptr = A_ptr + d * stride_a_d
        NUM_N_BLOCKS: tl.constexpr = BLOCK_N // NB

        # 2D carry tensor [NUM_N_BLOCKS, NB] — each row is one N-block's carry
        h_carry_2d = tl.zeros([NUM_N_BLOCKS, NB], dtype=tl.float32)
        nb_idx = tl.arange(0, NUM_N_BLOCKS)  # [NUM_N_BLOCKS] for row selection

        # === Main loop: full chunks ===
        for _chunk in range(num_full_chunks):
            # Load u, delta, z once per chunk — shared across N-blocks
            u_chunk = tl.load(u_ptrs).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs).to(tl.float32)
            z_chunk = tl.load(z_ptrs).to(tl.float32)

            # Softplus in log2 domain
            delta_chunk = delta_chunk + dbias
            delta_log2e = delta_chunk * LOG2E
            log2_sp = tl.where(
                delta_chunk <= 20.0,
                tl.math.log2(1.0 + tl.math.exp2(delta_log2e)),
                delta_log2e,
            )
            delta_sp = log2_sp * LN2
            sp_u = delta_sp * u_chunk  # [BL] strength reduction

            y_acc = tl.zeros([BLOCK_L], dtype=tl.float32)

            B_chunk_base = B_base + (_chunk * BLOCK_L)
            C_chunk_base = C_base + (_chunk * BLOCK_L)

            # N-inner loop: constexpr-bounded, compiler unrolls with known nb_start
            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB  # constexpr per unrolled iteration
                n_abs = nb_range + nb_start  # [NB]

                if EVEN_N:
                    # dstate == BLOCK_N: all N indices valid, no masks
                    A_nb = tl.load(A_base_ptr + n_abs).to(tl.float32)
                    B_nb = tl.load(
                        B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :]
                    ).to(tl.float32)
                    C_nb = tl.load(
                        C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :]
                    ).to(tl.float32)
                else:
                    n_valid = n_abs < dstate  # [NB]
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

                # deltaA from log2 domain directly (no * LOG2E round-trip)
                deltaA_nb = tl.math.exp2(A_nb[:, None] * log2_sp[None, :])
                # deltaBu: sp_u precomputed as delta_sp * u_chunk
                deltaBu_nb = sp_u[None, :] * B_nb

                if not EVEN_N:
                    # Mask invalid N to scan identity
                    deltaA_nb = tl.where(n_valid[:, None], deltaA_nb, 1.0)
                    deltaBu_nb = tl.where(n_valid[:, None], deltaBu_nb, 0.0)

                # [NB, BLOCK_L] scan along L
                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                # Row-masked gather: extract row _nb_i from h_carry_2d
                row_mask = (nb_idx == _nb_i)[:, None]  # [NUM_N_BLOCKS, 1] constexpr bool
                h_nb = tl.sum(tl.where(row_mask, h_carry_2d, 0.0), axis=0)  # [NB]

                # Apply carry from previous chunk
                h_all = prefix_a * h_nb[:, None] + prefix_b  # [NB, BLOCK_L]

                # Extract new carry (last L element per N row)
                new_carry_nb = tl.sum(h_all * last_mask[None, :], axis=1)  # [NB]

                # Row-masked scatter: update row _nb_i in h_carry_2d
                h_carry_2d = tl.where(row_mask, new_carry_nb[None, :], h_carry_2d)

                # Accumulate output
                y_acc += tl.sum(C_nb * h_all, axis=0)  # [BLOCK_L]

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16))

            u_ptrs += adv
            delta_ptrs += adv
            z_ptrs += adv
            out_ptrs += adv

        # === Remainder chunk ===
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

                # Row-masked gather
                row_mask = (nb_idx == _nb_i)[:, None]
                h_nb = tl.sum(tl.where(row_mask, h_carry_2d, 0.0), axis=0)
                h_all = prefix_a * h_nb[:, None] + prefix_b
                new_carry_nb = tl.sum(h_all * last_mask[None, :], axis=1)

                # Row-masked scatter
                h_carry_2d = tl.where(row_mask, new_carry_nb[None, :], h_carry_2d)

                y_acc += tl.sum(C_nb * h_all, axis=0)

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16), mask=l_mask)


# ============================================================
# Large-N kernel: dstate >= 32, dstate is power of 2
# EVEN_N (no n_mask) + scratch-buffer carry (no sel-matrix)
# ============================================================

def _configs_large():
    configs = []
    # NB == BLOCK_N fallback configs (no NB-blocking)
    for nb in [32, 64, 128]:
        for block_l in [16, 32, 64, 128]:
            configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb},
                                        num_warps=1, num_stages=1))
    # NB < BLOCK_N configs: scratch carry, larger BLOCK_L
    for nb in [2, 4, 8, 16]:
        for block_l in [16, 32, 64, 128, 256, 512]:
            for nw in [1, 2]:
                configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb},
                                            num_warps=nw, num_stages=1))
    return configs


def _prune_large(configs, named_args, **kwargs):
    """Keep NB == BLOCK_N or NB < BLOCK_N with BLOCK_N/NB <= 16."""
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
    # Pointers
    u_ptr, delta_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, delta_bias_ptr, out_ptr,
    scratch_ptr,  # (batch * dim * BLOCK_N,) fp32 scratch for carry state
    # Dimensions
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
    last_mask = (l_offs == (BLOCK_L - 1)).to(tl.float32)

    num_full_chunks = seqlen // BLOCK_L

    if NB == BLOCK_N:
        # ========== Full-N path: no n_mask (EVEN_N) ==========
        # dstate == BLOCK_N guaranteed by wrapper, so all N indices valid
        n_idx = tl.arange(0, BLOCK_N)

        # Load A[d, :] — no mask needed
        A_n = tl.load(A_ptr + d * stride_a_d + n_idx).to(tl.float32)

        h_carry = tl.zeros([BLOCK_N], dtype=tl.float32)

        B_ptrs = B_base + n_idx[:, None] * stride_bnl_n + l_offs[None, :]
        C_ptrs = C_base + n_idx[:, None] * stride_bnl_n + l_offs[None, :]

        for _chunk in range(num_full_chunks):
            u_chunk = tl.load(u_ptrs).to(tl.float32)
            delta_chunk = tl.load(delta_ptrs).to(tl.float32)
            z_chunk = tl.load(z_ptrs).to(tl.float32)
            # No n_mask on B/C loads — all N valid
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
            # No n_mask, only l_mask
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
        # ========== NB-blocked path: scratch carry + no n_mask (EVEN_N) ==========
        nb_range = tl.arange(0, NB)
        A_base_ptr = A_ptr + d * stride_a_d
        NUM_N_BLOCKS: tl.constexpr = BLOCK_N // NB

        # Scratch buffer: each program owns BLOCK_N floats for carry state
        scratch_base = scratch_ptr + pid * BLOCK_N
        # Zero carry in scratch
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
                n_abs = nb_range + nb_start  # [NB]
                # No n_valid mask — dstate == BLOCK_N, all indices valid

                A_nb = tl.load(A_base_ptr + n_abs).to(tl.float32)

                B_nb = tl.load(
                    B_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :]
                ).to(tl.float32)
                C_nb = tl.load(
                    C_chunk_base + n_abs[:, None] * stride_bnl_n + l_offs[None, :]
                ).to(tl.float32)

                deltaA_nb = tl.math.exp2(A_nb[:, None] * log2_sp[None, :])
                deltaBu_nb = sp_u[None, :] * B_nb
                # No masking needed — all N valid, all L valid (full chunk)

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                # Load carry from scratch (no mask)
                h_nb = tl.load(scratch_base + n_abs)

                h_all = prefix_a * h_nb[:, None] + prefix_b

                new_carry_nb = tl.sum(h_all * last_mask[None, :], axis=1)

                # Store carry to scratch (no mask)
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
                # No n_valid — all N valid

                A_nb = tl.load(A_base_ptr + n_abs).to(tl.float32)

                # Only l_mask, no n_mask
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

                # Only l_mask for scan identity
                deltaA_nb = tl.where(l_mask[None, :], deltaA_nb, 1.0)
                deltaBu_nb = tl.where(l_mask[None, :], deltaBu_nb, 0.0)

                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                h_nb = tl.load(scratch_base + n_abs)
                h_all = prefix_a * h_nb[:, None] + prefix_b
                new_carry_nb = tl.sum(h_all * last_mask[None, :], axis=1)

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

    dstate < 32: v016-identical kernel (no scratch, no extra args).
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
    grid = (batch * dim,)
    cache_key = (batch, dim, seqlen, dstate)

    # Dispatch: dstate >= 32 and power of 2 -> large-N kernel
    use_large = dstate >= 32 and (dstate & (dstate - 1)) == 0

    if use_large:
        # Large-N path: scratch buffer + no n_mask
        scratch = torch.empty(batch * dim * BLOCK_N, dtype=torch.float32, device=u.device)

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
        # Small-N path: with EVEN_N when dstate == BLOCK_N
        EVEN_N = (dstate == BLOCK_N)
        if cache_key in _config_cache_small:
            config_kwargs, nw, ns = _config_cache_small[cache_key]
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
            _selective_scan_fwd_small[grid](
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
