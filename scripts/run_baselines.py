#!/usr/bin/env python3
"""Phase B baseline measurements. Run as: python -u scripts/run_baselines.py <step>

Steps (each is a separate queued job):
  selftest   - Verify chunked ref == unchunked ref
  tolerances - Measure CUDA error vs chunked FP32 ref
  bandwidth  - Measure copy bandwidth (5 trials)
  cuda       - Time CUDA kernel on all shapes (5 trials, 50 reps)
  ref        - Time eager ref on small shapes (1 trial, 3 reps, L<=2048, 60s cap)
  compiled   - Time torch.compile ref (L<=512, 5 min cap)
  finalize   - Write BASELINE.md and baseline_runs.json
"""

import json
import os
import signal
import sys
import time
from pathlib import Path
from statistics import median, stdev

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness.ref import (
    make_inputs, run_ref_fp32, run_ref_unchunked, run_cuda,
    ref_will_oom, bytes_model, self_test_chunking,
)

HARNESS_DIR = Path(__file__).parent.parent / "harness"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def get_gpu_model():
    return torch.cuda.get_device_name(0)


def gpu_key():
    return get_gpu_model().replace(" ", "_")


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


def shape_key(s):
    return f"B{s['B']}_D{s['D']}_L{s['L']}_N{s['N']}"


def base_dir():
    d = RESULTS_DIR / "baselines" / gpu_key()
    d.mkdir(parents=True, exist_ok=True)
    return d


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


def make_record(impl_name, shape, all_times, bmin, peak_bw, note=None):
    if not all_times:
        return {"impl": impl_name, "shape": shape, "shape_key": shape_key(shape),
                "median_us": None, "note": note or "no data", "bytes_min": bmin}
    med = median(all_times)
    sorted_t = sorted(all_times)
    p10 = sorted_t[max(0, len(sorted_t) // 10)]
    p90 = sorted_t[min(len(sorted_t) - 1, 9 * len(sorted_t) // 10)]
    cv = stdev(all_times) / med if len(all_times) > 1 and med > 0 else 0
    gbps = bmin / (med * 1e-6) / 1e9 if med > 0 else 0
    pct_bw = (gbps / peak_bw * 100) if peak_bw else 0
    rec = {
        "impl": impl_name, "shape": shape, "shape_key": shape_key(shape),
        "median_us": round(med, 2), "p10_us": round(p10, 2), "p90_us": round(p90, 2),
        "cv": round(cv, 4), "trials_us": [round(t, 2) for t in all_times],
        "n_reps": len(all_times), "bytes_min": bmin,
        "gbps": round(gbps, 2), "pct_measured_bw": round(pct_bw, 1),
    }
    if note:
        rec["note"] = note
    return rec


def load_peak_bw():
    p = base_dir() / "peak.json"
    if p.exists():
        return json.loads(p.read_text()).get("measured_bandwidth_gbps")
    return None


def save_records(filename, records):
    """Append records to a JSON file in baselines dir."""
    p = base_dir() / filename
    existing = []
    if p.exists():
        existing = json.loads(p.read_text())
    existing.extend(records)
    p.write_text(json.dumps(existing, indent=2))


# --- Steps ---

def step_selftest():
    print("=== Self-test: chunked reference ===")
    result = self_test_chunking()
    (base_dir() / "selftest.json").write_text(json.dumps(result, indent=2))
    print("PASSED")


def bf16_ulp(x):
    """Return 1 ULP at the magnitude of x in BF16."""
    # BF16 has 8 mantissa bits (7 explicit + 1 implicit)
    # ULP at magnitude m = m * 2^-7
    return abs(x) * 2**-7 if x != 0 else 2**-133  # smallest BF16 subnormal


def step_tolerances():
    print("=== Measuring tolerances (normalized, per-shape) ===")
    gk = gpu_key()
    shapes = load_shapes()
    tolerances = {}
    for s in shapes:
        B, D, L, N = s["B"], s["D"], s["L"], s["N"]
        sk = shape_key(s)

        worst_normalized = 0.0
        worst_abs = 0.0
        worst_ulps = 0.0
        ref_max = 0.0
        for seed in [42, 123, 7, 999, 314]:
            inputs = make_inputs(B, D, L, N, seed=seed)
            out_ref = run_ref_fp32(*inputs)
            out_cuda = run_cuda(*inputs)

            ref_abs_max = out_ref.float().abs().max().item()
            ref_max = max(ref_max, ref_abs_max)
            diff = (out_cuda.float() - out_ref.float()).abs()
            abs_err = diff.max().item()
            normalized = abs_err / max(ref_abs_max, 1e-30)
            ulps = abs_err / bf16_ulp(ref_abs_max)

            worst_normalized = max(worst_normalized, normalized)
            worst_abs = max(worst_abs, abs_err)
            worst_ulps = max(worst_ulps, ulps)
            del inputs, out_ref, out_cuda, diff

        # Tolerance = 2× worst normalized, floor of 4 BF16 ULPs at output scale
        floor_ulps = 4
        floor_normalized = floor_ulps * bf16_ulp(ref_max) / max(ref_max, 1e-30)
        tol_normalized = max(worst_normalized * 2, floor_normalized)

        tolerances[sk] = {
            "cuda_normalized_err": round(worst_normalized, 10),
            "tolerance_normalized": round(tol_normalized, 10),
            "cuda_abs_err": round(worst_abs, 8),
            "cuda_ulps": round(worst_ulps, 2),
            "ref_abs_max": round(ref_max, 4),
        }
        print(f"  {sk}: norm_err={worst_normalized:.6e} tol={tol_normalized:.6e} "
              f"ulps={worst_ulps:.1f} ref_max={ref_max:.1f}")

    tol_path = HARNESS_DIR / "tolerances.json"
    all_tols = json.loads(tol_path.read_text()) if tol_path.exists() else {}
    all_tols[gk] = tolerances
    tol_path.write_text(json.dumps(all_tols, indent=2))
    print(f"Wrote {tol_path}")


def step_bandwidth():
    print("=== Measuring copy bandwidth ===")
    size = 256 * 1024 * 1024 // 4
    src = torch.randn(size, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    torch.cuda.synchronize()

    trials = []
    for i in range(5):
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); dst.copy_(src); e.record(); torch.cuda.synchronize()
        ms = s.elapsed_time(e)
        gbps = size * 4 * 2 / (ms * 1e-3) / 1e9
        trials.append(round(gbps, 2))
        print(f"  Trial {i+1}: {gbps:.1f} GB/s")

    measured = round(median(trials), 2)
    print(f"  Median: {measured} GB/s")
    (base_dir() / "peak.json").write_text(json.dumps({
        "measured_bandwidth_gbps": measured, "trials_gbps": trials, "tensor_bytes": size * 4
    }, indent=2))
    del src, dst


def step_cuda():
    print("=== Timing CUDA kernel (all shapes) ===")
    shapes = load_shapes()
    peak_bw = load_peak_bw()
    records = []
    for s in shapes:
        B, D, L, N = s["B"], s["D"], s["L"], s["N"]
        sk = shape_key(s)
        bmin = bytes_model(B, D, L, N)
        inputs = make_inputs(B, D, L, N, seed=42)
        all_times = []
        for trial in range(5):
            times = time_fn(run_cuda, inputs, n_rep=50)
            all_times.extend(times)
        rec = make_record("cuda", s, all_times, bmin, peak_bw)
        records.append(rec)
        print(f"  cuda {sk:30s} {rec['median_us']:10.1f} us  {rec['gbps']:8.1f} GB/s  {rec['pct_measured_bw']:5.1f}%  cv={rec['cv']:.4f}")
        del inputs
    save_records("cuda_timing.json", records)
    print(f"Wrote {len(records)} CUDA records")


def step_ref():
    print("=== Timing eager ref (L<=2048, 1 trial, 3 reps, 60s cap) ===")
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref

    def ref_fn(*args):
        u, delta, A, B_, C, D_, z, db = args
        return selective_scan_ref(u.float(), delta.float(), A, B_.float(), C.float(), D_,
                                  z=z.float(), delta_bias=db, delta_softplus=True)

    shapes = load_shapes()
    peak_bw = load_peak_bw()
    records = []
    for s in shapes:
        B, D, L, N = s["B"], s["D"], s["L"], s["N"]
        sk = shape_key(s)
        bmin = bytes_model(B, D, L, N)

        if L > 2048:
            records.append(make_record("ref_fp32", s, [], bmin, peak_bw, note="skipped: L>2048"))
            print(f"  ref_fp32 {sk:30s} skipped (L>2048)")
            continue

        if ref_will_oom(B, D, L, N):
            intermediate_gb = B * D * L * N * 4 / 1e9
            records.append(make_record("ref_fp32", s, [], bmin, peak_bw,
                           note=f"OOM (materializes B*D*L*N = {intermediate_gb:.1f} GB)"))
            print(f"  ref_fp32 {sk:30s} OOM ({intermediate_gb:.1f} GB intermediate)")
            continue

        inputs = make_inputs(B, D, L, N, seed=42)
        all_times = []
        t0 = time.time()
        try:
            times = time_fn(ref_fn, inputs, n_warmup=2, n_rep=3)
            all_times.extend(times)
        except torch.cuda.OutOfMemoryError:
            records.append(make_record("ref_fp32", s, [], bmin, peak_bw, note="OOM at runtime"))
            print(f"  ref_fp32 {sk:30s} OOM at runtime")
            torch.cuda.empty_cache()
            del inputs
            continue

        elapsed = time.time() - t0
        note = f"timeout ({elapsed:.0f}s)" if elapsed > 60 else None
        rec = make_record("ref_fp32", s, all_times, bmin, peak_bw, note=note)
        records.append(rec)
        med = rec.get("median_us", 0) or 0
        print(f"  ref_fp32 {sk:30s} {med:10.1f} us" + (f"  ({note})" if note else ""))
        del inputs

    # Same for ref_bf16 (same function, bf16 inputs upcast)
    for s in shapes:
        B, D, L, N = s["B"], s["D"], s["L"], s["N"]
        sk = shape_key(s)
        bmin = bytes_model(B, D, L, N)
        # Copy ref_fp32 result for ref_bf16 (same computation)
        fp32_match = [r for r in records if r["shape_key"] == sk and r["impl"] == "ref_fp32"]
        if fp32_match:
            r = dict(fp32_match[0])
            r["impl"] = "ref_bf16"
            records.append(r)

    save_records("ref_timing.json", records)
    print(f"Wrote {len(records)} ref records")


def step_compiled():
    print("=== Timing torch.compile ref (L<=512, 5 min cap) ===")
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
    compiled_ref = torch.compile(selective_scan_ref)

    def compiled_fn(*args):
        u, delta, A, B_, C, D_, z, db = args
        return compiled_ref(u.float(), delta.float(), A, B_.float(), C.float(), D_,
                            z=z.float(), delta_bias=db, delta_softplus=True)

    shapes = load_shapes()
    peak_bw = load_peak_bw()
    records = []
    for s in shapes:
        B, D, L, N = s["B"], s["D"], s["L"], s["N"]
        sk = shape_key(s)
        bmin = bytes_model(B, D, L, N)

        if L > 512:
            records.append(make_record("ref_compiled", s, [], bmin, peak_bw, note="skipped: L>512"))
            print(f"  ref_compiled {sk:30s} skipped (L>512)")
            continue

        if ref_will_oom(B, D, L, N):
            records.append(make_record("ref_compiled", s, [], bmin, peak_bw, note="OOM"))
            print(f"  ref_compiled {sk:30s} OOM")
            continue

        inputs = make_inputs(B, D, L, N, seed=42)
        t0 = time.time()
        all_times = []
        try:
            # Compile warmup (may take minutes)
            compiled_fn(*inputs)
            torch.cuda.synchronize()
            compile_time = time.time() - t0

            if compile_time > 300:
                records.append(make_record("ref_compiled", s, [], bmin, peak_bw,
                               note=f"timeout (compile took {compile_time:.0f}s)"))
                print(f"  ref_compiled {sk:30s} timeout (compile {compile_time:.0f}s)")
                del inputs
                continue

            times = time_fn(compiled_fn, inputs, n_warmup=2, n_rep=3)
            all_times.extend(times)
        except torch.cuda.OutOfMemoryError:
            records.append(make_record("ref_compiled", s, [], bmin, peak_bw, note="OOM"))
            print(f"  ref_compiled {sk:30s} OOM")
            torch.cuda.empty_cache()
            del inputs
            continue

        elapsed = time.time() - t0
        note = f"compile_time={compile_time:.0f}s" if compile_time > 10 else None
        rec = make_record("ref_compiled", s, all_times, bmin, peak_bw, note=note)
        records.append(rec)
        med = rec.get("median_us", 0) or 0
        print(f"  ref_compiled {sk:30s} {med:10.1f} us  (compile={compile_time:.0f}s)")
        del inputs

    save_records("compiled_timing.json", records)
    print(f"Wrote {len(records)} compiled records")


def step_finalize():
    print("=== Generating BASELINE.md ===")
    from harness.ref import flops_model, arithmetic_intensity as ai_fn

    gk = gpu_key()
    gm = get_gpu_model()
    with open(HARNESS_DIR / "gpus.yaml") as f:
        specs = yaml.safe_load(f).get(gk, {})
    peak_bw = load_peak_bw()
    fp32_tflops = specs.get("fp32_tflops", 31.2)

    # Ridge point: AI where BW ceiling meets compute ceiling
    ridge_ai = (fp32_tflops * 1e3) / peak_bw  # GFLOP/s / GB/s = FLOP/byte

    all_records = []
    for fname in ["cuda_timing.json", "ref_timing.json", "compiled_timing.json"]:
        p = base_dir() / fname
        if p.exists():
            all_records.extend(json.loads(p.read_text()))

    tol_path = HARNESS_DIR / "tolerances.json"
    tolerances = {}
    if tol_path.exists():
        tolerances = json.loads(tol_path.read_text()).get(gk, {})

    seen = set()
    shape_keys = []
    for r in all_records:
        sk = r["shape_key"]
        if sk not in seen:
            shape_keys.append(sk)
            seen.add(sk)

    # Parse shape params from shape_key
    def parse_sk(sk):
        parts = {p.split("_")[0] if "_" not in p else p[0]: int(p.split("_")[-1] if "_" in p else p[1:])
                 for p in sk.split("_") if p[0] in "BDLN"}
        # Simpler approach
        import re
        m = re.match(r'B(\d+)_D(\d+)_L(\d+)_N(\d+)', sk)
        return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))

    impls = ["ref_fp32", "ref_bf16", "ref_compiled", "cuda"]

    lines = [
        f"# Baseline — {gm}", "",
        "## Hardware",
        f"- GPU: {gm}",
        f"- Spec bandwidth: {specs.get('spec_bandwidth_gbps', '?')} GB/s",
        f"- Measured bandwidth: {peak_bw} GB/s",
        f"- SM count: {specs.get('sm_count', '?')}",
        f"- FP32 TFLOPS: {fp32_tflops}",
        f"- Roofline ridge point: AI = {ridge_ai:.1f} FLOP/byte",
        "", "## Timing (median µs)", "",
    ]

    header = f"| {'Shape':30s} |"
    for impl in impls:
        header += f" {impl:15s} |"
    header += " CUDA GB/s | %BW  | CUDA GFLOP/s | %FP32 | AI   | Bound    |"
    lines.append(header)
    sep = f"|{'-'*32}|" + f"{'-'*17}|" * len(impls) + f"{'-'*11}|{'-'*6}|{'-'*14}|{'-'*7}|{'-'*6}|{'-'*10}|"
    lines.append(sep)

    for sk in shape_keys:
        B, D, L, N = parse_sk(sk)
        bmin = bytes_model(B, D, L, N)
        flops = flops_model(B, D, L, N)
        ai = flops / bmin if bmin > 0 else 0

        row = f"| {sk:30s} |"
        cuda_gbps_val, cuda_med = 0, 0
        for impl in impls:
            match = [r for r in all_records if r["shape_key"] == sk and r["impl"] == impl]
            if match:
                m = match[0]
                if m.get("median_us") is not None:
                    row += f" {m['median_us']:13.1f}µs |"
                else:
                    note = m.get("note", "N/A")[:13]
                    row += f" {note:>13s}   |"
                if impl == "cuda" and m.get("median_us"):
                    cuda_med = m["median_us"]
                    cuda_gbps_val = bmin / (cuda_med * 1e-6) / 1e9
            else:
                row += f" {'':15s} |"

        pct_bw = cuda_gbps_val / peak_bw * 100 if peak_bw and cuda_gbps_val else 0
        gflops = flops / (cuda_med * 1e-6) / 1e9 if cuda_med > 0 else 0
        pct_fp32 = gflops / (fp32_tflops * 1e3) * 100

        # Classify: BW-bound if AI < ridge and %BW > %FP32, else compute or latency
        if ai < ridge_ai and pct_bw > pct_fp32:
            bound = "BW"
        elif pct_bw < 10 and pct_fp32 < 2:
            bound = "latency"
        else:
            bound = "compute"

        row += f" {cuda_gbps_val:9.1f} | {pct_bw:4.1f}% | {gflops:12.1f} | {pct_fp32:5.2f}% | {ai:4.1f} | {bound:8s} |"
        lines.append(row)

    lines.extend(["", "## Noise bands", "",
        "Within-job CV from 5 trials × 50 reps. Cross-node pending (single node so far).", "",
        f"| {'Shape':30s} | Within-job CV | Noise band |",
        f"|{'-'*32}|{'-'*15}|{'-'*12}|"])

    for sk in shape_keys:
        cuda_recs = [r for r in all_records if r["shape_key"] == sk and r["impl"] == "cuda" and r.get("cv") is not None]
        if cuda_recs:
            cv = cuda_recs[0]["cv"]
            band = max(0.02, 2 * cv)
            lines.append(f"| {sk:30s} | {cv:13.4f} | {band:10.2%} |")

    lines.extend(["", "## Tolerances (normalized: max_abs_err / max|ref|)", "",
        f"| {'Shape':30s} | norm_err  | tolerance | BF16 ulps | ref_max |",
        f"|{'-'*32}|{'-'*11}|{'-'*11}|{'-'*11}|{'-'*9}|"])
    for sk, tol in sorted(tolerances.items()):
        ne = tol.get("cuda_normalized_err", tol.get("cuda_worst_abs", 0))
        tn = tol.get("tolerance_normalized", tol.get("max_abs_err", 0))
        ulps = tol.get("cuda_ulps", 0)
        rm = tol.get("ref_abs_max", 0)
        lines.append(f"| {sk:30s} | {ne:9.2e} | {tn:9.2e} | {ulps:9.1f} | {rm:7.1f} |")

    text = "\n".join(lines) + "\n"
    (base_dir() / "BASELINE.md").write_text(text)

    # baseline_runs.json
    (base_dir() / "baseline_runs.json").write_text(json.dumps({
        "gpu_model": gm, "records": all_records
    }, indent=2))

    print(f"Wrote BASELINE.md and baseline_runs.json")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -u scripts/run_baselines.py <step>")
        print("Steps: selftest tolerances bandwidth cuda ref compiled finalize")
        sys.exit(1)

    step = sys.argv[1]
    steps = {
        "selftest": step_selftest,
        "tolerances": step_tolerances,
        "bandwidth": step_bandwidth,
        "cuda": step_cuda,
        "ref": step_ref,
        "compiled": step_compiled,
        "finalize": step_finalize,
    }
    if step not in steps:
        print(f"Unknown step: {step}")
        sys.exit(1)
    steps[step]()
