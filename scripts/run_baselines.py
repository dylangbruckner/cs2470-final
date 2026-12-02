#!/usr/bin/env python3
"""Phase B: Run all baseline measurements for the current GPU model.

Steps:
1. Measure tolerances (CUDA kernel error vs FP32 ref per shape)
2. Measure copy bandwidth (5 trials)
3. Time all 4 baseline implementations on all shapes (5 trials)
4. Write tolerances.json, peak.json, BASELINE.md, baseline_runs.json
"""

import json
import os
import sys
import time
from pathlib import Path
from statistics import median, stdev

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness.ref import make_inputs, run_ref_fp32, run_cuda, bytes_model, IMPLS


HARNESS_DIR = Path(__file__).parent.parent / "harness"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def get_gpu_model():
    return torch.cuda.get_device_name(0)


def load_shapes():
    with open(HARNESS_DIR / "shapes.yaml") as f:
        cfg = yaml.safe_load(f)
    shapes = []
    main = cfg["main"]
    for D in main["d_inner"]:
        for L in main["L"]:
            for B in main["B"]:
                shapes.append({"B": B, "D": D, "L": L, "N": main["N"], "dtype": main["dtype"]})
    sweep = cfg["dstate_sweep"]
    for N in sweep["N"]:
        shapes.append({"B": sweep["B"], "D": sweep["d_inner"], "L": sweep["L"], "N": N, "dtype": sweep["dtype"]})
    return shapes


def measure_tolerances(shapes, gpu_key):
    """Measure CUDA kernel error vs FP32 ref for all shapes."""
    print("=== Measuring tolerances ===")
    tolerances = {}
    for shape in shapes:
        B, D, L, N = shape["B"], shape["D"], shape["L"], shape["N"]
        shape_key = f"B{B}_D{D}_L{L}_N{N}"

        max_abs_errors = []
        max_rel_errors = []
        for seed in [42, 123, 7, 999, 314]:
            inputs = make_inputs(B, D, L, N, seed=seed)
            out_ref = run_ref_fp32(*inputs)
            out_cuda = run_cuda(*inputs)

            diff = (out_cuda.float() - out_ref.float()).abs()
            ref_scale = out_ref.float().abs().clamp(min=1.0)
            max_abs_errors.append(diff.max().item())
            max_rel_errors.append((diff / ref_scale).max().item())

        # Tolerance = 2x the max observed CUDA error
        worst_abs = max(max_abs_errors)
        worst_rel = max(max_rel_errors)
        tolerances[shape_key] = {
            "max_abs_err": round(worst_abs * 2, 8),
            "max_rel_err": round(worst_rel * 2, 8),
            "cuda_worst_abs": round(worst_abs, 8),
            "cuda_worst_rel": round(worst_rel, 8),
        }
        print(f"  {shape_key}: cuda_abs={worst_abs:.6e} tol={worst_abs*2:.6e}")

    # Write tolerances.json under gpu model key
    tol_path = HARNESS_DIR / "tolerances.json"
    if tol_path.exists():
        with open(tol_path) as f:
            all_tols = json.load(f)
    else:
        all_tols = {}

    all_tols[gpu_key] = tolerances
    with open(tol_path, "w") as f:
        json.dump(all_tols, f, indent=2)
    print(f"  Wrote {tol_path}")
    return tolerances


def measure_copy_bandwidth(gpu_key, n_trials=5):
    """Measure peak copy bandwidth with large tensor."""
    print("=== Measuring copy bandwidth ===")
    # 256 MB tensor
    size = 256 * 1024 * 1024 // 4  # float32 elements
    src = torch.randn(size, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)

    # Warmup
    for _ in range(3):
        dst.copy_(src)
    torch.cuda.synchronize()

    trials_gbps = []
    for i in range(n_trials):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        dst.copy_(src)
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end)
        bytes_copied = size * 4 * 2  # read + write
        gbps = bytes_copied / (ms * 1e-3) / 1e9
        trials_gbps.append(round(gbps, 2))
        print(f"  Trial {i+1}: {gbps:.1f} GB/s")

    measured = round(median(trials_gbps), 2)
    print(f"  Median: {measured} GB/s")

    peak = {
        "measured_bandwidth_gbps": measured,
        "trials_gbps": trials_gbps,
        "tensor_bytes": size * 4,
    }

    base_dir = RESULTS_DIR / "baselines" / gpu_key
    base_dir.mkdir(parents=True, exist_ok=True)
    with open(base_dir / "peak.json", "w") as f:
        json.dump(peak, f, indent=2)
    print(f"  Wrote {base_dir / 'peak.json'}")

    del src, dst
    return measured


def time_fn(fn, inputs, n_warmup=5, n_rep=50):
    for _ in range(n_warmup):
        fn(*inputs)
    torch.cuda.synchronize()

    l2_flush = torch.empty(32 * 1024 * 1024, device="cuda", dtype=torch.int8)
    times = []
    for _ in range(n_rep):
        l2_flush.zero_()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*inputs)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000)  # us
    del l2_flush
    return times


def run_timing_suite(shapes, peak_bw, n_trials=5, n_rep=50):
    """Time all 4 implementations on all shapes."""
    print("=== Timing baseline implementations ===")
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref

    compiled_ref = torch.compile(selective_scan_ref)

    def ref_fp32_fn(*args):
        u, delta, A, B_, C, D_, z, db = args
        return selective_scan_ref(u.float(), delta.float(), A, B_.float(), C.float(), D_,
                                  z=z.float(), delta_bias=db, delta_softplus=True)

    def compiled_fn(*args):
        u, delta, A, B_, C, D_, z, db = args
        return compiled_ref(u.float(), delta.float(), A, B_.float(), C.float(), D_,
                            z=z.float(), delta_bias=db, delta_softplus=True)

    impls = {
        "ref_fp32": ref_fp32_fn,
        "ref_bf16": ref_fp32_fn,  # same ref, BF16 inputs upcast
        "ref_compiled": compiled_fn,
        "cuda": run_cuda,
    }

    all_records = []
    for shape in shapes:
        B, D, L, N = shape["B"], shape["D"], shape["L"], shape["N"]
        shape_key = f"B{B}_D{D}_L{L}_N{N}"
        bmin = bytes_model(B, D, L, N)

        inputs = make_inputs(B, D, L, N, seed=42)

        for impl_name, fn in impls.items():
            all_times = []
            for trial in range(n_trials):
                times = time_fn(fn, inputs, n_rep=n_rep)
                all_times.extend(times)

            med = median(all_times)
            sorted_t = sorted(all_times)
            p10 = sorted_t[max(0, len(sorted_t) // 10)]
            p90 = sorted_t[min(len(sorted_t) - 1, 9 * len(sorted_t) // 10)]
            cv = stdev(all_times) / med if med > 0 else 0
            gbps = bmin / (med * 1e-6) / 1e9 if med > 0 else 0
            pct_bw = (gbps / peak_bw * 100) if peak_bw else 0

            rec = {
                "impl": impl_name,
                "shape": shape,
                "shape_key": shape_key,
                "median_us": round(med, 2),
                "p10_us": round(p10, 2),
                "p90_us": round(p90, 2),
                "cv": round(cv, 4),
                "trials_us": [round(t, 2) for t in all_times],
                "n_reps": len(all_times),
                "bytes_min": bmin,
                "gbps": round(gbps, 2),
                "pct_measured_bw": round(pct_bw, 1),
            }
            all_records.append(rec)
            print(f"  {impl_name:15s} {shape_key:30s} {med:10.1f} us  {gbps:8.1f} GB/s  {pct_bw:5.1f}%  cv={cv:.4f}")

    return all_records


def write_baseline_md(gpu_key, gpu_model, tolerances, peak_bw, records, specs):
    """Write BASELINE.md with tables."""
    base_dir = RESULTS_DIR / "baselines" / gpu_key
    base_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# Baseline — {gpu_model}",
        f"",
        f"## Hardware",
        f"- GPU: {gpu_model}",
        f"- Spec bandwidth: {specs.get('spec_bandwidth_gbps', '?')} GB/s",
        f"- Measured bandwidth: {peak_bw} GB/s",
        f"- SM count: {specs.get('sm_count', '?')}",
        f"- FP32 TFLOPS: {specs.get('fp32_tflops', '?')}",
        f"",
        f"## Timing (median µs)",
        f"",
    ]

    # Build table
    shapes = sorted(set(r["shape_key"] for r in records))
    impls = ["ref_fp32", "ref_bf16", "ref_compiled", "cuda"]

    header = f"| {'Shape':30s} |"
    for impl in impls:
        header += f" {impl:15s} |"
    header += " CUDA GB/s | CUDA %BW |"
    lines.append(header)

    sep = f"|{'-'*32}|"
    for _ in impls:
        sep += f"{'-'*17}|"
    sep += f"{'-'*11}|{'-'*10}|"
    lines.append(sep)

    for sk in shapes:
        row = f"| {sk:30s} |"
        cuda_gbps = ""
        cuda_pct = ""
        for impl in impls:
            match = [r for r in records if r["shape_key"] == sk and r["impl"] == impl]
            if match:
                row += f" {match[0]['median_us']:13.1f}µs |"
                if impl == "cuda":
                    cuda_gbps = f"{match[0]['gbps']:.1f}"
                    cuda_pct = f"{match[0]['pct_measured_bw']:.1f}%"
            else:
                row += f" {'':15s} |"
        row += f" {cuda_gbps:>9s} | {cuda_pct:>8s} |"
        lines.append(row)

    lines.append("")
    lines.append("## Noise bands")
    lines.append("")
    lines.append("Within-job CV computed from 5 trials × 50 reps. Cross-node pending (single node so far).")
    lines.append("")
    lines.append(f"| {'Shape':30s} | Within-job CV | Noise band |")
    lines.append(f"|{'-'*32}|{'-'*15}|{'-'*12}|")

    for sk in shapes:
        cuda_recs = [r for r in records if r["shape_key"] == sk and r["impl"] == "cuda"]
        if cuda_recs:
            cv = cuda_recs[0]["cv"]
            # noise_band = max(2%, 2*cross_node_cv). With one node, use max(2%, 2*within_cv)
            band = max(0.02, 2 * cv)
            lines.append(f"| {sk:30s} | {cv:13.4f} | {band:10.2%} |")

    lines.append("")
    lines.append("## Tolerances (CUDA vs FP32 ref)")
    lines.append("")
    lines.append(f"| {'Shape':30s} | CUDA max_abs | Tolerance (2x) |")
    lines.append(f"|{'-'*32}|{'-'*14}|{'-'*16}|")
    for sk, tol in sorted(tolerances.items()):
        lines.append(f"| {sk:30s} | {tol['cuda_worst_abs']:12.6e} | {tol['max_abs_err']:14.6e} |")

    text = "\n".join(lines) + "\n"
    (base_dir / "BASELINE.md").write_text(text)
    print(f"Wrote {base_dir / 'BASELINE.md'}")


def main():
    gpu_model = get_gpu_model()
    gpu_key = gpu_model.replace(" ", "_")
    print(f"GPU: {gpu_model} ({gpu_key})")

    with open(HARNESS_DIR / "gpus.yaml") as f:
        specs = yaml.safe_load(f).get(gpu_key, {})

    shapes = load_shapes()
    print(f"Shapes: {len(shapes)}")

    # 1. Tolerances
    tolerances = measure_tolerances(shapes, gpu_key)

    # 2. Copy bandwidth
    peak_bw = measure_copy_bandwidth(gpu_key)

    # 3. Timing suite
    records = run_timing_suite(shapes, peak_bw, n_trials=5, n_rep=50)

    # 4. Write outputs
    base_dir = RESULTS_DIR / "baselines" / gpu_key
    base_dir.mkdir(parents=True, exist_ok=True)

    # baseline_runs.json
    with open(base_dir / "baseline_runs.json", "w") as f:
        json.dump({"gpu_model": gpu_model, "records": records}, f, indent=2)

    # BASELINE.md
    write_baseline_md(gpu_key, gpu_model, tolerances, peak_bw, records, specs)

    print("\n=== Baselines complete ===")


if __name__ == "__main__":
    main()
