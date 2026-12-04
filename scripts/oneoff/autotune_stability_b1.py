#!/usr/bin/env python3
"""Run autotuning 5 times on B1_D2048_L512_N16 with v012, report config each time."""
import sys
sys.path.insert(0, ".")

import torch
from importlib.util import spec_from_file_location, module_from_spec
from triton.runtime.autotuner import Autotuner


def make_inputs(B, D, L, N, device="cuda", seed=42):
    g = torch.Generator(device=device).manual_seed(seed)
    dt = torch.bfloat16
    u = torch.randn(B, D, L, device=device, dtype=dt, generator=g)
    delta = torch.randn(B, D, L, device=device, dtype=dt, generator=g)
    A = -torch.rand(D, N, device=device, dtype=torch.float32, generator=g)
    B_mat = torch.randn(B, N, L, device=device, dtype=dt, generator=g)
    C = torch.randn(B, N, L, device=device, dtype=dt, generator=g)
    D_vec = torch.randn(D, device=device, dtype=torch.float32, generator=g)
    z = torch.randn(B, D, L, device=device, dtype=dt, generator=g)
    delta_bias = torch.randn(D, device=device, dtype=torch.float32, generator=g)
    return u, delta, A, B_mat, C, D_vec, z, delta_bias


print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Shape: B1_D2048_L512_N16")
print()

for trial in range(5):
    # Fresh module load each time to clear autotuner cache
    spec = spec_from_file_location(f"impl_{trial}", "kernels/scan_v012.py")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)

    inputs = make_inputs(1, 2048, 512, 16)

    # Run 10 calls to trigger autotuning
    for _ in range(10):
        mod.selective_scan_fn(*inputs)
    torch.cuda.synchronize()

    # Find autotuner and report
    for name in dir(mod):
        obj = getattr(mod, name)
        if isinstance(obj, Autotuner):
            best = obj.best_config
            # Also report timing
            if hasattr(obj, 'configs_timings'):
                timings = obj.configs_timings
                sorted_t = sorted(timings.items(), key=lambda x: x[1][0])
                top3 = [(str(c), t[0]) for c, t in sorted_t[:3]]
                print(f"Trial {trial}: {best}")
                print(f"  Top 3: {top3}")
            else:
                print(f"Trial {trial}: {best}")

print("\nDone")
