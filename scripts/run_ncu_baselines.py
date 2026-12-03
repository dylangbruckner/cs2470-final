#!/usr/bin/env python3
"""Run ncu profiles on the CUDA selective_scan kernel for 4 representative shapes."""

import os
import subprocess
import sys
import torch
from pathlib import Path

NCU = "/usr/local/cuda-13.0/bin/ncu"

SHAPES = [
    ("small_L", 8, 2048, 512, 16),
    ("large_L", 8, 2048, 8192, 16),
    ("large_D", 8, 5120, 2048, 16),
    ("dstate_sweep", 8, 2048, 2048, 64),
]

gpu = torch.cuda.get_device_name(0)
print(f"GPU: {gpu}")

os.makedirs("ncu", exist_ok=True)

for tag, B, D, L, N in SHAPES:
    print(f"\nProfiling {tag}: B={B} D={D} L={L} N={N}")

    script = f"""\
import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
torch.manual_seed(42)
u = torch.randn({B},{D},{L},device="cuda",dtype=torch.bfloat16)
d = torch.randn({B},{D},{L},device="cuda",dtype=torch.bfloat16)
A = -torch.rand({D},{N},device="cuda",dtype=torch.float32)
Bm = torch.randn({B},{N},{L},device="cuda",dtype=torch.bfloat16)
C = torch.randn({B},{N},{L},device="cuda",dtype=torch.bfloat16)
Dv = torch.randn({D},device="cuda",dtype=torch.float32)
z = torch.randn({B},{D},{L},device="cuda",dtype=torch.bfloat16)
db = torch.randn({D},device="cuda",dtype=torch.float32)
# Warmup
for _ in range(3):
    selective_scan_fn(u,d,A,Bm,C,Dv,z=z,delta_bias=db,delta_softplus=True)
torch.cuda.synchronize()
# Profiled iteration
selective_scan_fn(u,d,A,Bm,C,Dv,z=z,delta_bias=db,delta_softplus=True)
torch.cuda.synchronize()
"""
    script_path = f"/tmp/ncu_profile_{tag}.py"
    with open(script_path, "w") as f:
        f.write(script)

    # Use -k to filter to selective_scan kernels only
    cmd = [NCU, "--set", "full", "--import-source", "yes",
           "-k", "regex:selective_scan",
           "--launch-count", "1",
           "-f", "-o", f"ncu/cuda_{tag}", "python", script_path]
    print(f"  Running: {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(f"  ncu FAILED (exit {r.returncode})")
        print(f"  stderr: {r.stderr[-500:]}")
        continue

    lines = r.stdout.strip().split("\n")
    for line in lines[-10:]:
        print(f"  {line}")

    # Export CSV
    csv_path = f"ncu/cuda_{tag}.csv"
    cmd2 = [NCU, "--import", f"ncu/cuda_{tag}.ncu-rep", "--page", "details", "--csv"]
    with open(csv_path, "w") as csvf:
        r2 = subprocess.run(cmd2, stdout=csvf, stderr=subprocess.PIPE, text=True, timeout=120)
    if r2.returncode == 0:
        print(f"  Exported {csv_path}")
    else:
        print(f"  CSV export failed: {r2.stderr[-200:]}")

print("\nDone")
