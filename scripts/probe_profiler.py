#!/usr/bin/env python3
"""Probe torch.profiler event attributes on this torch version."""
import torch

with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
) as p:
    x = torch.randn(100, device="cuda")
    y = x + x
    torch.cuda.synchronize()

for e in p.events():
    if e.device_type == torch.autograd.DeviceType.CUDA:
        attrs = sorted([a for a in dir(e) if not a.startswith("_") and "time" in a.lower() or "dur" in a.lower() or "elapsed" in a.lower() or "cuda" in a.lower()])
        print(f"CUDA event attrs with time/dur/elapsed/cuda: {attrs}")
        for a in attrs:
            try:
                v = getattr(e, a)
                if not callable(v):
                    print(f"  {a} = {v}")
            except Exception as ex:
                print(f"  {a} -> {ex}")
        break

# Also check key_averages
print()
for e in p.key_averages():
    if e.count > 0:
        attrs = sorted([a for a in dir(e) if not a.startswith("_") and ("time" in a.lower() or "dur" in a.lower() or "cuda" in a.lower())])
        print(f"key_averages attrs: {attrs}")
        for a in attrs:
            try:
                v = getattr(e, a)
                if not callable(v):
                    print(f"  {a} = {v}")
            except Exception as ex:
                print(f"  {a} -> {ex}")
        break
