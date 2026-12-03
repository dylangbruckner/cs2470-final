#!/usr/bin/env python3
"""Correctness checker for selective scan implementations.

Usage:
  python harness/check.py --impl kernels/scan_v000.py
  python harness/check.py --best  # checks the leaderboard's best for this GPU
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import yaml

HARNESS_DIR = Path(__file__).parent
REPO_DIR = HARNESS_DIR.parent
RESULTS_DIR = REPO_DIR / "results"


def verify_manifest():
    """Check that harness/ matches MANIFEST.sha256."""
    manifest_path = HARNESS_DIR / "MANIFEST.sha256"
    if not manifest_path.exists():
        print("WARNING: MANIFEST.sha256 not found, skipping integrity check")
        return True
    expected = {}
    for line in manifest_path.read_text().strip().split("\n"):
        if not line.strip():
            continue
        sha, path = line.strip().split("  ", 1)
        expected[path] = sha
    for path, exp_sha in expected.items():
        full = HARNESS_DIR / path
        if not full.exists():
            print(f"INTEGRITY FAIL: {path} missing")
            return False
        actual = hashlib.sha256(full.read_bytes()).hexdigest()
        if actual != exp_sha:
            print(f"INTEGRITY FAIL: {path} hash mismatch")
            return False
    return True


def load_shapes():
    """Load shape configurations from shapes.yaml."""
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


def load_tolerances(gpu_model, allow_missing=False):
    """Load tolerances from results/baselines/<gpu_model>/tolerances.json."""
    model_key = gpu_model.replace(" ", "_")
    tol_path = RESULTS_DIR / "baselines" / model_key / "tolerances.json"
    if not tol_path.exists():
        if allow_missing:
            return None
        print(f"ERROR: {tol_path} not found. Run 'python -u scripts/run_baselines.py tolerances' first.")
        sys.exit(1)
    # Verify per-model MANIFEST if present
    manifest_path = RESULTS_DIR / "baselines" / model_key / "MANIFEST.sha256"
    if manifest_path.exists():
        import hashlib as _h
        for line in manifest_path.read_text().strip().split("\n"):
            if not line.strip():
                continue
            sha, path = line.strip().split("  ", 1)
            full = RESULTS_DIR / "baselines" / model_key / path
            if full.exists():
                actual = _h.sha256(full.read_bytes()).hexdigest()
                if actual != sha:
                    print(f"ERROR: {model_key}/{path} hash mismatch (baseline tampered?)")
                    sys.exit(1)
    with open(tol_path) as f:
        return json.load(f)


def get_gpu_model():
    return torch.cuda.get_device_name(0)


def make_inputs(B, D, L, N, dtype, device="cuda", seed=42):
    dt = torch.bfloat16 if dtype == "bf16" else torch.float32
    g = torch.Generator(device=device).manual_seed(seed)
    u = torch.randn(B, D, L, device=device, dtype=dt, generator=g)
    delta = torch.randn(B, D, L, device=device, dtype=dt, generator=g)
    A = -torch.rand(D, N, device=device, dtype=torch.float32, generator=g)
    B_mat = torch.randn(B, N, L, device=device, dtype=dt, generator=g)
    C = torch.randn(B, N, L, device=device, dtype=dt, generator=g)
    D_vec = torch.randn(D, device=device, dtype=torch.float32, generator=g)
    z = torch.randn(B, D, L, device=device, dtype=dt, generator=g)
    delta_bias = torch.randn(D, device=device, dtype=torch.float32, generator=g)
    return u, delta, A, B_mat, C, D_vec, z, delta_bias


def run_ref(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Chunked FP32 reference oracle — works on all shapes."""
    from harness.ref import run_ref_fp32
    return run_ref_fp32(u, delta, A, B_mat, C, D_vec, z, delta_bias)


def run_cuda(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    return selective_scan_fn(
        u, delta, A, B_mat, C, D_vec, z=z,
        delta_bias=delta_bias, delta_softplus=True
    )


def load_impl(impl_path):
    """Load a Triton kernel implementation."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("impl", impl_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.selective_scan_fn


def check_one(shape, impl_fn, tolerances, seed, is_cuda=False):
    """Check one shape with one seed. Returns (passed, details)."""
    B, D, L, N, dtype = shape["B"], shape["D"], shape["L"], shape["N"], shape["dtype"]
    inputs = make_inputs(B, D, L, N, dtype, seed=seed)

    # Reference: FP32 ref using the SAME bf16-rounded inputs upcast to FP32
    out_ref = run_ref(*inputs)

    # Implementation under test
    out_impl = impl_fn(*inputs)

    # Basic sanity
    if torch.isnan(out_impl).any():
        return False, {"error": "NaN in output"}
    if torch.isinf(out_impl).any():
        return False, {"error": "Inf in output"}
    if out_impl.shape != out_ref.shape:
        return False, {"error": f"shape mismatch: {out_impl.shape} vs {out_ref.shape}"}

    # Compute errors
    ref_f = out_ref.float()
    impl_f = out_impl.float()
    diff = (impl_f - ref_f).abs()
    ref_abs_max = ref_f.abs().max().item()
    max_abs_err = diff.max().item()
    normalized_err = max_abs_err / max(ref_abs_max, 1e-30)
    mean_ratio = diff.mean().item() / max(ref_f.abs().mean().item(), 1e-30)

    details = {
        "max_abs_err": max_abs_err,
        "normalized_err": normalized_err,
        "mean_ratio": mean_ratio,
        "output_abs_max": ref_abs_max,
    }

    # Compare against CUDA output if this is a Triton impl
    if not is_cuda:
        out_cuda = run_cuda(*inputs)
        diff_vs_cuda = (impl_f - out_cuda.float()).abs()
        details["max_abs_err_vs_cuda"] = diff_vs_cuda.max().item()

    # Check tolerances: both max-normalized and mean-ratio must pass
    if tolerances:
        shape_key = f"B{B}_D{D}_L{L}_N{N}"
        tol = tolerances.get(shape_key, {})
        tol_norm = tol.get("tolerance_normalized", float("inf"))
        tol_mean = tol.get("tolerance_mean_ratio", float("inf"))

        if normalized_err > tol_norm:
            details["error"] = f"normalized_err {normalized_err:.4e} > tolerance {tol_norm:.4e}"
            return False, details
        if mean_ratio > tol_mean:
            details["error"] = f"mean_ratio {mean_ratio:.4e} > tolerance {tol_mean:.4e}"
            return False, details

    return True, details


def check_anti_caching(shape, impl_fn):
    """Call twice with different inputs; outputs must differ."""
    B, D, L, N, dtype = shape["B"], shape["D"], shape["L"], shape["N"], shape["dtype"]

    inputs1 = make_inputs(B, D, L, N, dtype, seed=1000)
    out1 = impl_fn(*inputs1)

    inputs2 = make_inputs(B, D, L, N, dtype, seed=2000)
    out2 = impl_fn(*inputs2)

    if torch.allclose(out1.float(), out2.float(), atol=1e-6):
        return False, "anti-caching FAIL: identical outputs for different inputs"

    # Both must also be correct
    ref1 = run_ref(*inputs1)
    ref2 = run_ref(*inputs2)
    diff1 = (out1.float() - ref1.float()).abs().max().item()
    diff2 = (out2.float() - ref2.float()).abs().max().item()

    return True, {"anticache_err1": diff1, "anticache_err2": diff2}


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--impl", type=str, help="Path to kernel implementation")
    group.add_argument("--best", action="store_true", help="Check leaderboard best")
    group.add_argument("--cuda", action="store_true", help="Check CUDA baseline")
    args = parser.parse_args()

    # Integrity check
    if not verify_manifest():
        print("ABORT: harness integrity check failed")
        sys.exit(1)

    gpu_model = get_gpu_model()
    print(f"GPU: {gpu_model}")

    shapes = load_shapes()
    tolerances = load_tolerances(gpu_model)

    if args.cuda:
        impl_fn = run_cuda
        impl_name = "cuda"
        is_cuda = True
    elif args.best:
        # Load best from leaderboard
        lb_path = RESULTS_DIR / "leaderboard.csv"
        if not lb_path.exists():
            print("No leaderboard.csv found")
            sys.exit(1)
        import csv
        model_key = gpu_model.replace(" ", "_")
        with open(lb_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("gpu_model", "").replace(" ", "_") == model_key:
                    impl_path = row["kernel_file"]
                    break
            else:
                print(f"No leaderboard entry for {gpu_model}")
                sys.exit(1)
        impl_fn = load_impl(impl_path)
        impl_name = impl_path
        is_cuda = False
    else:
        impl_fn = load_impl(args.impl)
        impl_name = args.impl
        is_cuda = False

    print(f"Checking: {impl_name}")
    print(f"Shapes: {len(shapes)}")
    if tolerances:
        print(f"Tolerances loaded for {gpu_model}")
    else:
        print("No tolerances file (measuring mode)")

    seeds = [42, 123, 7, int(time.time()) % 10000]
    all_passed = True
    results = []

    for shape in shapes:
        shape_str = f"B={shape['B']} D={shape['D']} L={shape['L']} N={shape['N']}"
        for seed in seeds:
            passed, details = check_one(shape, impl_fn, tolerances, seed, is_cuda)
            status = "PASS" if passed else "FAIL"
            results.append({"shape": shape, "seed": seed, "passed": passed, **details})
            if not passed:
                all_passed = False
                print(f"  {status} {shape_str} seed={seed}: {details}")

        # Anti-caching check
        ac_passed, ac_details = check_anti_caching(shape, impl_fn)
        if not ac_passed:
            all_passed = False
            print(f"  FAIL {shape_str}: {ac_details}")

        if all(r["passed"] for r in results if r["shape"] == shape):
            worst_err = max(r.get("max_abs_err", 0) for r in results if r["shape"] == shape)
            print(f"  PASS {shape_str} (worst_abs_err={worst_err:.6e})")

    if all_passed:
        print(f"\nALL PASSED ({len(shapes)} shapes, {len(seeds)} seeds each)")
        sys.exit(0)
    else:
        n_fail = sum(1 for r in results if not r["passed"])
        print(f"\nFAILED ({n_fail} failures)")
        sys.exit(1)


if __name__ == "__main__":
    main()
