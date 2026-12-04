#!/usr/bin/env python3
"""Profile driver that completes autotuning before the ncu-captured call.

Usage:
    python scripts/profile_driver.py <impl> <shape> [--emit-config FILE] [--pin-config FILE]

    impl:  path to kernel file (e.g. kernels/scan_v012.py) or "cuda"
    shape: B<B>_D<D>_L<L>_N<N> (e.g. B8_D2048_L2048_N16)

Modes:
  (default)       Run 10 warmup calls, print selected config, profiled call in NVTX range.
  --emit-config   Run 10 warmup calls, write selected config to JSON, exit (no NVTX call).
  --pin-config    Load config from JSON, pin it into the Autotuner (skips benchmarking),
                  then run profiled call in NVTX range. Asserts best_config matches pinned.
"""

import argparse
import json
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


def find_autotuners(impl_mod):
    """Find all triton.runtime.autotuner.Autotuner instances in a module."""
    from triton.runtime.autotuner import Autotuner
    found = []
    for name in dir(impl_mod):
        obj = getattr(impl_mod, name)
        if isinstance(obj, Autotuner):
            found.append((name, obj))
    return found


def config_to_dict(config):
    """Serialize a triton.Config to a JSON-safe dict."""
    return {
        "kwargs": config.kwargs,
        "num_warps": config.num_warps,
        "num_stages": config.num_stages,
        "num_ctas": config.num_ctas,
        "maxnreg": config.maxnreg,
    }


def dict_to_config(d):
    """Deserialize a dict back to a triton.Config."""
    import triton
    return triton.Config(
        kwargs=d["kwargs"],
        num_warps=d["num_warps"],
        num_stages=d["num_stages"],
        num_ctas=d.get("num_ctas", 1),
        maxnreg=d.get("maxnreg", None),
    )


def pin_autotuners(impl_mod, config_data):
    """Replace each Autotuner's configs with the single pinned config.

    config_data: dict mapping kernel_name -> config_dict.
    When len(configs)==1, Triton Autotuner skips benchmarking entirely.
    """
    autotuners = find_autotuners(impl_mod)
    if not autotuners:
        print("WARNING: no autotuned kernels found in module", file=sys.stderr)
        return

    for name, autotuner in autotuners:
        if name not in config_data:
            print(f"SKIPPED pin: {name} (not called for this shape)")
            continue
        pinned = dict_to_config(config_data[name])
        autotuner.configs = [pinned]
        # Clear cache so the pinned config is used fresh
        autotuner.cache.clear()
        print(f"PINNED: {name} -> {pinned}")


def get_kernel_regs_spills(impl_mod):
    """Extract n_regs and n_spills from the CompiledKernel in JITFunction cache.

    After a kernel runs, JITFunction.cache[device][key] holds a CompiledKernel
    with .n_regs and .n_spills attributes.
    """
    from triton.runtime.autotuner import Autotuner
    from triton.runtime.jit import JITFunction
    results = {}
    for name in dir(impl_mod):
        obj = getattr(impl_mod, name)
        if not isinstance(obj, Autotuner):
            continue
        # Walk the fn chain to find JITFunction
        jit_fn = obj.fn
        while not isinstance(jit_fn, JITFunction) and hasattr(jit_fn, 'fn'):
            jit_fn = jit_fn.fn
        if not isinstance(jit_fn, JITFunction):
            print(f"KERNEL_REGS_DEBUG: {name}: bottom of chain is {type(jit_fn).__name__}, not JITFunction",
                  file=sys.stderr)
            continue
        if not hasattr(jit_fn, 'cache'):
            print(f"KERNEL_REGS_DEBUG: {name}: JITFunction has no cache attr", file=sys.stderr)
            continue
        # jit_fn.cache is a defaultdict(dict) keyed by device_id
        found = False
        for device_id in jit_fn.cache:
            device_cache = jit_fn.cache[device_id]
            if not isinstance(device_cache, dict):
                print(f"KERNEL_REGS_DEBUG: {name}: cache[{device_id}] is {type(device_cache).__name__}",
                      file=sys.stderr)
                continue
            for key, compiled_kernel in device_cache.items():
                if hasattr(compiled_kernel, 'n_regs'):
                    results[name] = {
                        "n_regs": compiled_kernel.n_regs,
                        "n_spills": compiled_kernel.n_spills,
                    }
                    found = True
                    break
            if found:
                break
        if not found:
            n_devices = len(jit_fn.cache)
            n_entries = sum(len(v) if isinstance(v, dict) else 0 for v in jit_fn.cache.values())
            print(f"KERNEL_REGS_DEBUG: {name}: {n_devices} devices, {n_entries} cache entries, "
                  f"no CompiledKernel with n_regs found", file=sys.stderr)
    return results


def main():
    parser = argparse.ArgumentParser(description="Profile driver with NVTX range")
    parser.add_argument("impl", help="Kernel file path or 'cuda'")
    parser.add_argument("shape", help="Shape string B<B>_D<D>_L<L>_N<N>")
    parser.add_argument("--emit-config", metavar="FILE",
                        help="Write selected config to JSON and exit (no NVTX call)")
    parser.add_argument("--pin-config", metavar="FILE",
                        help="Pin config from JSON before profiled call (skip autotuning under ncu)")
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

    # --- --pin-config mode: pin before any calls ---
    if args.pin_config and impl_mod is not None:
        with open(args.pin_config) as f:
            config_data = json.load(f)
        pin_autotuners(impl_mod, config_data)
        # Single warmup call to compile the pinned config
        print("Phase 1: warmup with pinned config (1 call)...")
        fn(*inputs)
        torch.cuda.synchronize()

        # Verify best_config matches pinned
        autotuners = find_autotuners(impl_mod)
        for name, autotuner in autotuners:
            if name not in config_data:
                continue  # not called for this shape
            best = getattr(autotuner, 'best_config', None)
            if best is None:
                continue  # not called for this shape
            pinned = config_data[name]
            if best.kwargs != pinned["kwargs"] or best.num_warps != pinned["num_warps"]:
                print(f"FATAL: best_config mismatch for {name}: "
                      f"got {best}, expected {pinned}", file=sys.stderr)
                sys.exit(1)
            print(f"SELECTED_CONFIG: kernel={name} {best}")

        # Print regs/spills
        regs_info = get_kernel_regs_spills(impl_mod)
        for kname, info in regs_info.items():
            print(f"KERNEL_REGS: kernel={kname} n_regs={info['n_regs']} n_spills={info['n_spills']}")

    elif args.emit_config:
        # --- --emit-config mode: autotune normally, save config, exit ---
        print("Phase 1: warmup + autotuning (10 calls)...")
        for _ in range(10):
            fn(*inputs)
        torch.cuda.synchronize()

        if impl_mod is not None:
            autotuners = find_autotuners(impl_mod)
            config_data = {}
            for name, autotuner in autotuners:
                best = getattr(autotuner, 'best_config', None)
                if best is None:
                    print(f"SKIPPED: {name} (not called for this shape)")
                    continue
                config_data[name] = config_to_dict(best)
                print(f"SELECTED_CONFIG: kernel={name} {best}")

            with open(args.emit_config, 'w') as f:
                json.dump(config_data, f, indent=2)
            print(f"Wrote config to {args.emit_config}")

            # Pin selected config and re-run once so n_regs comes from the
            # selected config, not an arbitrary autotuned variant in the cache
            pin_autotuners(impl_mod, config_data)
            fn(*inputs)
            torch.cuda.synchronize()

            regs_info = get_kernel_regs_spills(impl_mod)
            for kname, info in regs_info.items():
                print(f"KERNEL_REGS: kernel={kname} n_regs={info['n_regs']} n_spills={info['n_spills']}")
        else:
            print("SELECTED_CONFIG: cuda (no Triton autotuning)")

        print("emit-config: done (no NVTX call)")
        return

    else:
        # --- Default mode: autotune + NVTX profiled call ---
        print("Phase 1: warmup + autotuning (10 calls)...")
        for _ in range(10):
            fn(*inputs)
        torch.cuda.synchronize()

        if impl_mod is not None:
            autotuners = find_autotuners(impl_mod)
            config_data = {}
            for name, autotuner in autotuners:
                best = getattr(autotuner, 'best_config', None)
                if best is None:
                    print(f"SKIPPED: {name} (not called for this shape)")
                    continue
                config_data[name] = config_to_dict(best)
                print(f"SELECTED_CONFIG: kernel={name} {best}")

            # Pin selected config and re-run once so n_regs comes from the
            # selected config, not an arbitrary autotuned variant in the cache
            pin_autotuners(impl_mod, config_data)
            fn(*inputs)
            torch.cuda.synchronize()

            regs_info = get_kernel_regs_spills(impl_mod)
            for kname, info in regs_info.items():
                print(f"KERNEL_REGS: kernel={kname} n_regs={info['n_regs']} n_spills={info['n_spills']}")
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
