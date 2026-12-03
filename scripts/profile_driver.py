#!/usr/bin/env python3
"""Profile driver that completes autotuning before the ncu-captured call.

Usage:
    python scripts/profile_driver.py <impl> <shape>

    impl:  path to kernel file (e.g. kernels/scan_v012.py) or "cuda"
    shape: B<B>_D<D>_L<L>_N<N> (e.g. B8_D2048_L2048_N16)

Workflow:
  1. Build inputs matching the shape.
  2. Run the kernel ~10 times so Triton autotuning completes.
  3. Print the selected config (best_config) to stdout.
  4. Run ONE call inside an NVTX "profile" range with synchronize,
     so ncu --nvtx --nvtx-include "profile/" --launch-count 1
     captures exactly the post-autotune kernel.
"""

import argparse
import re
import sys

import torch


def parse_shape(shape_str):
    """Parse B<B>_D<D>_L<L>_N<N> into dict."""
    m = re.match(r"B(\d+)_D(\d+)_L(\d+)_N(\d+)", shape_str)
    if not m:
        print(f"ERROR: cannot parse shape '{shape_str}', expected B<B>_D<D>_L<L>_N<N>", file=sys.stderr)
        sys.exit(1)
    return {"B": int(m.group(1)), "D": int(m.group(2)),
            "L": int(m.group(3)), "N": int(m.group(4))}


def make_inputs(B, D, L, N, device="cuda", seed=42):
    """Build inputs identical to harness/bench.py:make_inputs (bf16)."""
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


def get_best_config(impl_mod, kernel_name=None):
    """Extract best_config from the autotuned JIT kernel in the module."""
    import triton
    # Walk module attributes looking for autotuned kernels
    for name in dir(impl_mod):
        obj = getattr(impl_mod, name)
        if hasattr(obj, "best_config"):
            if kernel_name is None or kernel_name in name:
                return name, obj.best_config
    return None, None


def main():
    parser = argparse.ArgumentParser(description="Profile driver with NVTX range")
    parser.add_argument("impl", help="Kernel file path or 'cuda'")
    parser.add_argument("shape", help="Shape string B<B>_D<D>_L<L>_N<N>")
    args = parser.parse_args()

    shape = parse_shape(args.shape)
    B, D, L, N = shape["B"], shape["D"], shape["L"], shape["N"]

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Shape: B={B} D={D} L={L} N={N}")

    inputs = make_inputs(B, D, L, N)

    is_cuda = args.impl.lower() == "cuda"

    if is_cuda:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as cuda_fn
        def fn(*inp):
            return cuda_fn(inp[0], inp[1], inp[2], inp[3], inp[4], inp[5],
                           z=inp[6], delta_bias=inp[7], delta_softplus=True)
        impl_mod = None
    else:
        from importlib.util import spec_from_file_location, module_from_spec
        spec = spec_from_file_location("impl", args.impl)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        impl_mod = mod
        fn = lambda *inp: mod.selective_scan_fn(*inp)

    # --- Phase 1: warmup / autotuning (10 calls) ---
    print("Phase 1: warmup + autotuning (10 calls)...")
    for i in range(10):
        fn(*inputs)
    torch.cuda.synchronize()

    # --- Print selected config ---
    if impl_mod is not None:
        kernel_name, best = get_best_config(impl_mod)
        if best is not None:
            print(f"SELECTED_CONFIG: kernel={kernel_name} {best}")
        else:
            print("SELECTED_CONFIG: (no autotuned kernel found or not yet tuned)")
    else:
        print("SELECTED_CONFIG: cuda (no Triton autotuning)")

    # --- Phase 2: single profiled call inside NVTX range ---
    print("Phase 2: profiled call inside NVTX 'profile' range...")
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("profile")
    fn(*inputs)
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()

    print("profile-driver: done")


if __name__ == "__main__":
    main()
