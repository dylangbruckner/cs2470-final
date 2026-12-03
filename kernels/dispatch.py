"""Dispatch: select the leaderboard-best kernel for the current GPU.

Usage:
    from kernels.dispatch import selective_scan_fn
    out = selective_scan_fn(u, delta, A, B, C, D, z, delta_bias)

Falls back to the best 'generic' version for unknown devices.
"""

import csv
import importlib.util
from pathlib import Path

import torch

REPO_DIR = Path(__file__).parent.parent
LEADERBOARD = REPO_DIR / "results" / "leaderboard.csv"

_cached_fn = {}


def _load_impl(kernel_file):
    """Load a kernel module and return its selective_scan_fn."""
    path = REPO_DIR / kernel_file
    spec = importlib.util.spec_from_file_location("impl", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.selective_scan_fn


def _get_best_kernel(gpu_model):
    """Read leaderboard.csv and find the best kernel for this GPU model."""
    if not LEADERBOARD.exists():
        return None

    model_key = gpu_model.replace(" ", "_")
    best = None

    with open(LEADERBOARD) as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_model = row.get("gpu_model", "").replace(" ", "_")
            if row_model == model_key:
                best = row["kernel_file"]
                break

    return best


def selective_scan_fn(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Dispatch to the best kernel for the current GPU."""
    gpu_model = torch.cuda.get_device_name(0)

    if gpu_model not in _cached_fn:
        kernel_file = _get_best_kernel(gpu_model)

        if kernel_file is None:
            # Fallback: try scan_v000
            kernel_file = "kernels/scan_v000.py"

        _cached_fn[gpu_model] = _load_impl(kernel_file)

    return _cached_fn[gpu_model](u, delta, A, B_mat, C, D_vec, z, delta_bias)
