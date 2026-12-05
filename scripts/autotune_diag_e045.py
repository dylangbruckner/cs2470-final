#!/usr/bin/env python3
"""Autotuner robustness diagnostic (e045).

For each of 3 shapes, times every valid small-N config after a 30s sustained
warmup (to reach L4 thermal steady state).  Reports autotuner pick vs true best.

Usage:
  python -u scripts/autotune_diag_e045.py --impl kernels/scan_v036.py
"""

import argparse
import json
import os
import sys
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median

import torch

REPO = Path(__file__).resolve().parent.parent

# Shapes to diagnose (from Idea #2a)
DIAG_SHAPES = [
    {"B": 1, "D": 2048, "L": 512, "N": 16, "dtype": "bf16"},
    {"B": 1, "D": 1536, "L": 8192, "N": 16, "dtype": "bf16"},
    {"B": 8, "D": 2048, "L": 2048, "N": 16, "dtype": "bf16"},
]


def load_impl(path):
    spec = spec_from_file_location("impl", path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_inputs(B, D, L, N, dtype_str="bf16", seed=42):
    torch.manual_seed(seed)
    dt = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    device = "cuda"
    u = torch.randn(B, D, L, device=device, dtype=dt)
    delta = torch.randn(B, D, L, device=device, dtype=dt)
    A = -torch.rand(D, N, device=device, dtype=torch.float32).abs() - 0.5
    B_mat = torch.randn(B, N, L, device=device, dtype=dt)
    C = torch.randn(B, N, L, device=device, dtype=dt)
    D_vec = torch.randn(D, device=device, dtype=torch.float32)
    z = torch.randn(B, D, L, device=device, dtype=dt)
    delta_bias = torch.randn(D, device=device, dtype=torch.float32)
    return u, delta, A, B_mat, C, D_vec, z, delta_bias


def time_config(kernel_fn, inputs, config_kwargs, num_warps, num_stages,
                block_n, even_n, n_warmup=10, n_rep=100):
    """Time a specific config using CUDA events with L2 flush."""
    B_val, D_val, L_val, N_val = inputs[0].shape[0], inputs[0].shape[1], inputs[0].shape[2], inputs[2].shape[1]
    grid = (B_val * D_val,)
    out = torch.empty_like(inputs[0])

    # Build args: u, delta, A, B, C, D, z, delta_bias, out, batch, dim, seqlen, dstate
    args = list(inputs) + [out, B_val, D_val, L_val, N_val]

    def run():
        out_fresh = torch.empty_like(inputs[0])
        args_run = list(inputs) + [out_fresh, B_val, D_val, L_val, N_val]
        kernel_fn[grid](
            *args_run,
            BLOCK_N=block_n,
            EVEN_N=even_n,
            num_warps=num_warps,
            num_stages=num_stages,
            **config_kwargs,
        )

    # Warmup
    for _ in range(n_warmup):
        run()
    torch.cuda.synchronize()

    # L2 flush buffer
    l2_flush = torch.empty(32 * 1024 * 1024, device="cuda", dtype=torch.int8)

    times = []
    for _ in range(n_rep):
        l2_flush.zero_()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000)  # ms -> us

    del l2_flush
    return median(times)


def sustained_warmup(impl_fn, seconds=30):
    """Run kernel in tight loop for `seconds` to reach thermal steady state."""
    print(f"Sustained warmup for {seconds}s ...", flush=True)
    inputs = make_inputs(8, 2048, 2048, 16)
    start = time.monotonic()
    count = 0
    while time.monotonic() - start < seconds:
        impl_fn(*inputs)
        count += 1
        if count % 100 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    print(f"Warmup done: {count} calls in {elapsed:.1f}s", flush=True)


def get_autotuner_pick(autotuned_kernel, shape):
    """Trigger autotuner and return chosen config."""
    B, D, L, N = shape["B"], shape["D"], shape["L"], shape["N"]
    cache_key = (B, D, L, N)

    inputs = make_inputs(B, D, L, N, shape["dtype"])
    out = torch.empty_like(inputs[0])
    grid = (B * D,)
    block_n = 1
    while block_n < N:
        block_n *= 2
    even_n = (N == block_n)

    autotuned_kernel[grid](
        *inputs, out,
        B, D, L, N,
        BLOCK_N=block_n,
        EVEN_N=even_n,
    )
    torch.cuda.synchronize()

    # Extract chosen config
    best = None
    try:
        best = autotuned_kernel.cache.get(cache_key)
    except (AttributeError, TypeError):
        pass
    if best is None:
        best = getattr(autotuned_kernel, 'best_config', None)

    if best is not None:
        return {
            "BLOCK_L": best.kwargs.get("BLOCK_L"),
            "NB": best.kwargs.get("NB"),
            "num_warps": best.num_warps,
            "num_stages": best.num_stages,
        }
    return None


def get_valid_configs(prune_fn, all_configs, block_n):
    """Get pruned config list for a given BLOCK_N."""
    named_args = {"BLOCK_N": block_n}
    return prune_fn(all_configs, named_args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", required=True)
    parser.add_argument("--warmup-seconds", type=int, default=30)
    parser.add_argument("--n-rep", type=int, default=100)
    args = parser.parse_args()

    import triton

    mod = load_impl(args.impl)

    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name}", flush=True)
    print(f"Impl: {args.impl}", flush=True)

    # Get kernel and config functions
    autotuned_kernel = mod._selective_scan_fwd_small
    kernel_fn = autotuned_kernel.fn
    all_configs = mod._configs_small()
    prune_fn = mod._prune_small

    results = {"gpu_model": gpu_name, "impl": args.impl, "shapes": []}

    # Sustained warmup
    sustained_warmup(mod.selective_scan_fn, args.warmup_seconds)

    for shape in DIAG_SHAPES:
        B, D, L, N = shape["B"], shape["D"], shape["L"], shape["N"]
        block_n = triton.next_power_of_2(N)
        even_n = (N == block_n)
        shape_key = f"B{B}_D{D}_L{L}_N{N}"
        print(f"\n=== {shape_key} ===", flush=True)

        # Get autotuner's pick
        pick = get_autotuner_pick(autotuned_kernel, shape)
        print(f"Autotuner pick: {pick}", flush=True)

        # Sustained re-warmup between shapes (10s)
        sustained_warmup(mod.selective_scan_fn, 10)

        # Get valid configs
        valid_configs = get_valid_configs(prune_fn, all_configs, block_n)
        print(f"Testing {len(valid_configs)} configs ...", flush=True)

        inputs = make_inputs(B, D, L, N, shape["dtype"])

        config_results = []
        for cfg in valid_configs:
            bl = cfg.kwargs["BLOCK_L"]
            nb = cfg.kwargs["NB"]
            nw = cfg.num_warps
            ns = cfg.num_stages

            try:
                t = time_config(
                    kernel_fn, inputs,
                    {"BLOCK_L": bl, "NB": nb},
                    num_warps=nw, num_stages=ns,
                    block_n=block_n, even_n=even_n,
                    n_rep=args.n_rep,
                )
                config_results.append({
                    "BLOCK_L": bl, "NB": nb,
                    "num_warps": nw, "num_stages": ns,
                    "median_us": round(t, 2),
                })
                is_pick = (pick and bl == pick["BLOCK_L"] and nb == pick["NB"]
                           and nw == pick["num_warps"])
                marker = " <-- PICK" if is_pick else ""
                print(f"  BL={bl:4d} NB={nb:3d} nw={nw} ns={ns}: {t:8.2f} us{marker}",
                      flush=True)
            except Exception as e:
                print(f"  BL={bl:4d} NB={nb:3d} nw={nw} ns={ns}: FAILED ({e})",
                      flush=True)

        # Find true best
        if config_results:
            config_results.sort(key=lambda x: x["median_us"])
            best_cfg = config_results[0]
            best_time = best_cfg["median_us"]

            # Find autotuner pick's time
            pick_time = None
            if pick:
                for cr in config_results:
                    if (cr["BLOCK_L"] == pick["BLOCK_L"] and
                        cr["NB"] == pick["NB"] and
                        cr["num_warps"] == pick["num_warps"]):
                        pick_time = cr["median_us"]
                        break

            gap_pct = None
            if pick_time and best_time > 0:
                gap_pct = round((pick_time - best_time) / best_time * 100, 2)

            shape_result = {
                "shape": shape_key,
                "autotuner_pick": pick,
                "autotuner_pick_time_us": pick_time,
                "true_best": {
                    "BLOCK_L": best_cfg["BLOCK_L"],
                    "NB": best_cfg["NB"],
                    "num_warps": best_cfg["num_warps"],
                    "median_us": best_time,
                },
                "gap_pct": gap_pct,
                "top5": config_results[:5],
                "all_configs": config_results,
            }
            results["shapes"].append(shape_result)

            print(f"\n  True best: BL={best_cfg['BLOCK_L']} NB={best_cfg['NB']} "
                  f"nw={best_cfg['num_warps']} -> {best_time:.2f} us", flush=True)
            if pick_time:
                print(f"  Pick time: {pick_time:.2f} us (gap: {gap_pct}%)", flush=True)
            else:
                print(f"  Pick time: not found in config list", flush=True)

    # Summary
    print("\n" + "=" * 60, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 60, flush=True)
    any_bad = False
    for sr in results["shapes"]:
        gap = sr["gap_pct"]
        status = "OK" if gap is not None and abs(gap) <= 2.0 else "SUBOPTIMAL"
        if status == "SUBOPTIMAL":
            any_bad = True
        gap_str = f"{gap:+.1f}%" if gap is not None else "N/A"
        print(f"  {sr['shape']}: pick gap = {gap_str} [{status}]", flush=True)

    results["any_suboptimal"] = any_bad
    print(f"\nAny suboptimal: {any_bad}", flush=True)

    # Write results
    out_path = Path(os.environ.get("RUN_DIR", ".")) / "autotune_diag.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
