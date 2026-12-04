#!/usr/bin/env python3
"""Measure host overhead: bench-style time vs kernel time vs CPU wrapper time.

Usage: python scripts/host_overhead.py <impl> <shapes...>
  impl: kernel file path or "cuda"
  shapes: B<B>_D<D>_L<L>_N<N> ...

Reports per shape:
  - bench_us: CUDA-event timed (same as harness/bench.py time_fn)
  - kernel_us: GPU kernel duration via torch.profiler (selective_scan only)
  - pre_launch_us: bench_us - kernel_us (wrapper + launch overhead)
  - cpu_us: perf_counter over 1000 calls without sync (Python + launch, no kernel wait)
"""

import argparse
import re
import sys
import time

import torch


def parse_shape(s):
    m = re.match(r"B(\d+)_D(\d+)_L(\d+)_N(\d+)", s)
    if not m:
        print(f"ERROR: bad shape '{s}'", file=sys.stderr)
        sys.exit(1)
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))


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


def bench_style_time(fn, inputs, n_warmup=5, n_rep=50):
    """Time exactly like harness/bench.py: CUDA events, L2 flush, sync per call."""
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
        times.append(start.elapsed_time(end) * 1000)  # ms -> us
    del l2_flush
    from statistics import median
    return median(times)


def profiler_kernel_time(fn, inputs, n_warmup=5, n_rep=50):
    """Get mean selective_scan GPU kernel duration via torch.profiler.

    Uses device_time_total (torch 2.6+). Filters to selective_scan kernel only,
    excluding L2-flush fill and other non-scan kernels.
    """
    for _ in range(n_warmup):
        fn(*inputs)
    torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
    ) as prof:
        for _ in range(n_rep):
            fn(*inputs)
            torch.cuda.synchronize()

    # Look at individual CUDA events; use cuda_time_total (torch 2.6+)
    total_scan_us = 0.0
    scan_count = 0
    for evt in prof.events():
        if evt.device_type == torch.autograd.DeviceType.CUDA:
            name = evt.name.lower()
            # Match selective_scan kernel; exclude fill/memset/memcpy
            if "selective_scan" in name or "_selective_scan" in name:
                total_scan_us += evt.cuda_time_total
                scan_count += 1

    if scan_count == 0:
        # Fallback: sum all CUDA kernels except obvious non-scan ones
        for evt in prof.events():
            if evt.device_type == torch.autograd.DeviceType.CUDA:
                name = evt.name.lower()
                if "memset" in name or "memcpy" in name or "fill" in name:
                    continue
                total_scan_us += evt.cuda_time_total
                scan_count += 1

    if scan_count > 0:
        return total_scan_us / n_rep
    return 0.0


def cpu_wrapper_time(fn, inputs, n_calls=1000):
    """CPU time per call: perf_counter over n_calls, no sync after warmup."""
    for _ in range(10):
        fn(*inputs)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_calls):
        fn(*inputs)
    t1 = time.perf_counter()
    return (t1 - t0) / n_calls * 1e6  # seconds -> us


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("impl", help="Kernel file path or 'cuda'")
    parser.add_argument("shapes", nargs="+", help="Shape strings")
    args = parser.parse_args()

    is_cuda = args.impl.lower() == "cuda"
    if is_cuda:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as cuda_fn
        def fn(*inp):
            return cuda_fn(inp[0], inp[1], inp[2], inp[3], inp[4], inp[5],
                           z=inp[6], delta_bias=inp[7], delta_softplus=True)
        impl_name = "cuda"
    else:
        from importlib.util import spec_from_file_location, module_from_spec
        spec = spec_from_file_location("impl", args.impl)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = mod.selective_scan_fn
        impl_name = args.impl

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Impl: {impl_name}")
    print()
    print(f"{'Shape':<28} {'bench_us':>10} {'kernel_us':>10} {'prelaunch_us':>12} {'cpu_us':>10}")
    print("-" * 76)

    for shape_str in args.shapes:
        B, D, L, N = parse_shape(shape_str)
        inputs = make_inputs(B, D, L, N)

        bench_us = bench_style_time(fn, inputs)
        kernel_us = profiler_kernel_time(fn, inputs)
        prelaunch_us = bench_us - kernel_us
        cpu_us = cpu_wrapper_time(fn, inputs)

        print(f"{shape_str:<28} {bench_us:>10.1f} {kernel_us:>10.1f} {prelaunch_us:>12.1f} {cpu_us:>10.1f}")

    # Print wrapper analysis for Triton impl
    if not is_cuda:
        print()
        print("=== v012 wrapper per-call ops (from selective_scan_fn source) ===")
        print("1. u.shape -> batch, dim, seqlen (tuple unpack)")
        print("2. A.shape[1] -> dstate")
        print("3. .contiguous() x6 (u, delta, A, B_mat, C, z) — no-op if already contiguous")
        print("4. torch.empty_like(u) -> allocate output")
        print("5. triton.next_power_of_2(dstate) -> BLOCK_N")
        print("6. grid = (batch * dim,) -> tuple creation")
        print("7. kernel launch (Triton autotuner dispatch + CUDA launch)")
        print("8. 14x .stride() calls for stride args")


if __name__ == "__main__":
    main()
