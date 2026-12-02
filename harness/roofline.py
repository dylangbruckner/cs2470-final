#!/usr/bin/env python3
"""Roofline model: compute ceilings per GPU model from gpus.yaml and peak.json."""

import json
import sys
from pathlib import Path
import yaml

HARNESS_DIR = Path(__file__).parent
RESULTS_DIR = HARNESS_DIR.parent / "results"


def get_ceilings(gpu_model):
    """Return dict with spec_bw, measured_bw, fp32_tflops for the given model."""
    with open(HARNESS_DIR / "gpus.yaml") as f:
        gpus = yaml.safe_load(f)

    key = gpu_model.replace(" ", "_")
    spec = gpus.get(key, {})

    result = {
        "gpu_model": gpu_model,
        "spec_bandwidth_gbps": spec.get("spec_bandwidth_gbps"),
        "fp32_tflops": spec.get("fp32_tflops"),
        "sm_count": spec.get("sm_count"),
        "shared_mem_per_sm_kb": spec.get("shared_mem_per_sm_kb"),
        "l2_cache_mb": spec.get("l2_cache_mb"),
    }

    peak_path = RESULTS_DIR / "baselines" / key / "peak.json"
    if peak_path.exists():
        with open(peak_path) as f:
            peak = json.load(f)
        result["measured_bandwidth_gbps"] = peak.get("measured_bandwidth_gbps")
        result["copy_trials_gbps"] = peak.get("trials_gbps", [])
    else:
        result["measured_bandwidth_gbps"] = None

    return result


def arithmetic_intensity(bytes_min, flops):
    """AI = flops / bytes."""
    return flops / bytes_min if bytes_min > 0 else 0


def roofline_bound(ai, peak_bw_gbps, peak_tflops):
    """Attainable performance (GFLOPS) under roofline model."""
    bw_bound = ai * peak_bw_gbps  # GFLOPS
    compute_bound = peak_tflops * 1000  # GFLOPS
    return min(bw_bound, compute_bound)


if __name__ == "__main__":
    import torch
    gpu_model = torch.cuda.get_device_name(0)
    ceilings = get_ceilings(gpu_model)
    print(json.dumps(ceilings, indent=2))
