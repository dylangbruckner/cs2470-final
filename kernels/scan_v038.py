"""scan_v038: Scratch carry for small-N NB-blocked path.

Experiment e042 — Replace 2D row-masked carry with scratch-buffer carry.

Change vs parent (scan_v036.py / e040):
  NB-blocked path: replace h_carry_2d [NUM_N_BLOCKS, NB] with per-program
  scratch buffer in L1. Carry gather/scatter become tl.load/tl.store instead
  of row-masked tl.where+tl.sum/tl.where.

  Key insight: 2D carry cost scales with NUM_N_BLOCKS (more FSEL/FADD per
  iteration), penalizing small NB. Scratch carry cost is flat (load+store),
  enabling autotuner to pick NB=2 (regs ~128, occupancy ~32%) or NB=1
  without carry penalty. Also add NB=1 configs.

Parent: scan_v036.py (e040)
Prior: e020 (scratch vs sel-matrix on A10G, rejected).
Diff: e020 tested scratch vs sel-matrix; this tests scratch vs 2D carry
      on L4 where issue-bound profile values instruction savings more.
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
    # v007 fallback configs: NB matches each possible BLOCK_N value
    for nb in [16, 32, 64, 128]:
        for block_l in [16, 32, 64, 128]:
            configs.append(triton.Config({'BLOCK_L': block_l, 'NB': nb},
                                        num_warps=1, num_stages=1))
    # NB < BLOCK_N configs: smaller scan state, larger BLOCK_L
    # Added NB=1 for scratch carry (flat carry cost enables smallest NB)
    for nb in [1, 2, 4, 8]:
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
    # Pointers
    u_ptr, delta_ptr, A_ptr, B_ptr, C_ptr, D_ptr, z_ptr, delta_bias_ptr, out_ptr,
    scratch_ptr,  # (batch * dim * BLOCK_N,) fp32 scratch for carry state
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

    # B, C: (B, N, L) contiguous where N = dstate
    stride_bnl_b = dstate * seqlen
    stride_bnl_n = seqlen

    # A: (D, N) contiguous where N = dstate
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

    # Precompute pointer blocks — hoisted out of loop
    l_offs = tl.arange(0, BLOCK_L)  # [BLOCK_L]
    u_ptrs = u_base + l_offs
    delta_ptrs = delta_base + l_offs
    z_ptrs = z_base + l_offs
    out_ptrs = out_base + l_offs

    adv = BLOCK_L

    # Carry extraction mask (constexpr boolean — compiler may optimize one-hot)
    is_last = (l_offs == (BLOCK_L - 1))  # [BLOCK_L] boolean

    num_full_chunks = seqlen // BLOCK_L

    if NB == BLOCK_N:
        # ========== v007 fallback path (unchanged from v036) ==========
        n_idx = tl.arange(0, BLOCK_N)  # [BLOCK_N]

        if EVEN_N:
            A_n = tl.load(A_ptr + d * stride_a_d + n_idx).to(tl.float32)
        else:
            n_mask = n_idx < dstate
            A_n = tl.load(
                A_ptr + d * stride_a_d + n_idx,
                mask=n_mask, other=0.0
            ).to(tl.float32)

        B_ptrs = B_base + n_idx[:, None] * stride_bnl_n + l_offs[None, :]
        C_ptrs = C_base + n_idx[:, None] * stride_bnl_n + l_offs[None, :]

        # === Main loop: full chunks ===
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
            sp_u = delta_sp * u_chunk  # [BL] strength reduction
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

        # === Remainder chunk ===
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

    else:
        # ========== NB-blocked path: SCRATCH CARRY (replaces 2D row-masked) ==========
        # Each program owns BLOCK_N floats of scratch for carry state.
        # Carry gather = tl.load, scatter = tl.store. Cost is flat O(NB)
        # regardless of NUM_N_BLOCKS, unlike 2D carry's O(NUM_N_BLOCKS * NB).
        nb_range = tl.arange(0, NB)       # [NB]
        A_base_ptr = A_ptr + d * stride_a_d
        NUM_N_BLOCKS: tl.constexpr = BLOCK_N // NB

        # Scratch buffer: each program owns BLOCK_N floats
        scratch_base = scratch_ptr + pid * BLOCK_N
        # Zero carry in scratch
        n_init = tl.arange(0, BLOCK_N)
        tl.store(scratch_base + n_init, tl.zeros([BLOCK_N], dtype=tl.float32))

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

            B_chunk_base = B_base + (_chunk * BLOCK_L)
            C_chunk_base = C_base + (_chunk * BLOCK_L)

            # N-inner loop: constexpr-bounded, compiler unrolls
            for _nb_i in range(NUM_N_BLOCKS):
                nb_start = _nb_i * NB  # constexpr per unrolled iteration
                n_abs = nb_range + nb_start  # [NB]

                if EVEN_N:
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

                # deltaA from log2 domain directly
                deltaA_nb = tl.math.exp2(A_nb[:, None] * log2_sp[None, :])
                # deltaBu: sp_u precomputed as delta_sp * u_chunk
                deltaBu_nb = sp_u[None, :] * B_nb

                if not EVEN_N:
                    deltaA_nb = tl.where(n_valid[:, None], deltaA_nb, 1.0)
                    deltaBu_nb = tl.where(n_valid[:, None], deltaBu_nb, 0.0)

                # [NB, BLOCK_L] scan along L
                prefix_a, prefix_b = tl.associative_scan(
                    (deltaA_nb, deltaBu_nb), axis=1, combine_fn=_scan_combine
                )

                # Load carry from scratch (flat cost: NB loads)
                h_nb = tl.load(scratch_base + n_abs)  # [NB]

                # Apply carry from previous chunk
                h_all = prefix_a * h_nb[:, None] + prefix_b  # [NB, BLOCK_L]

                # Extract new carry (last L element per N row)
                new_carry_nb = tl.sum(tl.where(is_last[None, :], h_all, 0.0), axis=1)  # [NB]

                # Store carry to scratch (flat cost: NB stores)
                tl.store(scratch_base + n_abs, new_carry_nb)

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

                # Load carry from scratch
                h_nb = tl.load(scratch_base + n_abs)
                h_all = prefix_a * h_nb[:, None] + prefix_b
                new_carry_nb = tl.sum(tl.where(is_last[None, :], h_all, 0.0), axis=1)

                # Store carry to scratch
                tl.store(scratch_base + n_abs, new_carry_nb)

                y_acc += tl.sum(C_nb * h_all, axis=0)

            y_acc = y_acc + D_val * u_chunk
            out_chunk = y_acc * z_chunk * tl.sigmoid(z_chunk)
            tl.store(out_ptrs, out_chunk.to(tl.bfloat16), mask=l_mask)


# ============================================================
# Large-N kernel: dstate >= 32, dstate is power of 2
# EVEN_N (no n_mask) + scratch-buffer carry (no sel-matrix)
# (Unchanged from v036)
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
    is_last = (l_offs == (BLOCK_L - 1))  # boolean

    num_full_chunks = seqlen // BLOCK_L

    if NB == BLOCK_N:
        # ========== Full-N path: no n_mask (EVEN_N) ==========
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

                # Load carry from scratch (no mask)
                h_nb = tl.load(scratch_base + n_abs)

                h_all = prefix_a * h_nb[:, None] + prefix_b

                new_carry_nb = tl.sum(tl.where(is_last[None, :], h_all, 0.0), axis=1)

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

    dstate < 32: small-N kernel with scratch carry for NB-blocked path.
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

    # Scratch buffer: used by both small-N (NB-blocked) and large-N paths
    scratch = torch.empty(batch * dim * BLOCK_N, dtype=torch.float32, device=u.device)

    # Dispatch: dstate >= 32 and power of 2 -> large-N kernel
    use_large = dstate >= 32 and (dstate & (dstate - 1)) == 0

    if use_large:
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
                scratch,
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
                scratch,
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
