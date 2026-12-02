#!/bin/bash
set -euo pipefail

# === Pinned stack ===
# Python 3.11, torch 2.6.0+cu124, mamba-ssm 2.2.4 prebuilt wheel
# No causal-conv1d (stretch goal only)
# gcc 11.5 fine for torch ≤2.7

MAMBA_SSM_WHEEL="https://github.com/state-spaces/mamba/releases/download/v2.2.4/mamba_ssm-2.2.4+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
CONSTRAINTS="$(cd "$(dirname "$0")" && pwd)/constraints.txt"
NCU=/usr/local/cuda-13.0/bin/ncu

eval "$(conda shell.bash hook)"

# Idempotent: remove any existing env first
echo "=== Removing existing mamba-opt env (if any) ==="
conda env remove -n mamba-opt -y 2>/dev/null || true
rm -rf "$HOME/.conda/envs/mamba-opt"

echo "=== Creating conda env mamba-opt ==="
mamba create -y -n mamba-opt python=3.11
conda activate mamba-opt

echo "=== Installing torch 2.6.0+cu124 via uv ==="
uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

echo "=== Installing mamba-ssm 2.2.4 prebuilt wheel (no deps) ==="
uv pip install --no-deps "$MAMBA_SSM_WHEEL"

echo "=== Installing mamba-ssm runtime deps under constraints ==="
uv pip install -c "$CONSTRAINTS" \
    triton==3.2.0 \
    einops \
    packaging \
    ninja \
    numpy \
    "transformers<4.46"

echo "=== Verification: versions ==="
python -c "
import torch
print(f'torch: {torch.__version__}')
print(f'torch.cuda.version: {torch.version.cuda}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'CXX11_ABI: {torch._C._GLIBCXX_USE_CXX11_ABI}')

import triton
print(f'triton: {triton.__version__}')

import mamba_ssm
print(f'mamba_ssm: {mamba_ssm.__version__}')

from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
print('selective_scan_fn imported OK')
print('selective_scan_ref imported OK')
"

echo "=== Verification: selective_scan correctness ==="
python -c "
import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref

torch.manual_seed(42)
B, D, L, N = 2, 64, 128, 16
device = 'cuda'

# --- (a) FP32 inputs: selective_scan_fn vs selective_scan_ref, both FP32 ---
u     = torch.randn(B, D, L, device=device, dtype=torch.float32)
delta = torch.randn(B, D, L, device=device, dtype=torch.float32)
A     = -torch.rand(D, N, device=device, dtype=torch.float32)
B_    = torch.randn(B, N, L, device=device, dtype=torch.float32)
C     = torch.randn(B, N, L, device=device, dtype=torch.float32)
D_    = torch.randn(D, device=device, dtype=torch.float32)
z     = torch.randn(B, D, L, device=device, dtype=torch.float32)
delta_bias = torch.randn(D, device=device, dtype=torch.float32)

out_ref_fp32 = selective_scan_ref(
    u, delta, A, B_, C, D_,
    z=z, delta_bias=delta_bias, delta_softplus=True
)
out_cuda_fp32 = selective_scan_fn(
    u, delta, A, B_, C, D_, z=z, delta_bias=delta_bias, delta_softplus=True
)

diff_fp32 = (out_cuda_fp32 - out_ref_fp32).abs()
max_abs_fp32 = diff_fp32.max().item()
abs_max_fp32 = out_ref_fp32.abs().max().item()
# Relative error with scale-aware denominator
max_rel_fp32 = (diff_fp32 / (out_ref_fp32.abs().clamp(min=1.0))).max().item()
print(f'(a) FP32 inputs: max_abs_err={max_abs_fp32:.6e}  max_rel_err={max_rel_fp32:.6e}  output_abs_max={abs_max_fp32:.4f}')
assert max_abs_fp32 < 1e-3, f'FP32 absolute error too large: {max_abs_fp32}'
print('(a) PASS')

# --- (b) BF16 inputs: selective_scan_fn(bf16) vs selective_scan_ref(bf16 upcast to fp32) ---
torch.manual_seed(42)
u_bf   = torch.randn(B, D, L, device=device, dtype=torch.bfloat16)
d_bf   = torch.randn(B, D, L, device=device, dtype=torch.bfloat16)
B_bf   = torch.randn(B, N, L, device=device, dtype=torch.bfloat16)
C_bf   = torch.randn(B, N, L, device=device, dtype=torch.bfloat16)
z_bf   = torch.randn(B, D, L, device=device, dtype=torch.bfloat16)

out_ref_bf = selective_scan_ref(
    u_bf.float(), d_bf.float(), A, B_bf.float(), C_bf.float(), D_,
    z=z_bf.float(), delta_bias=delta_bias, delta_softplus=True
)
out_cuda_bf = selective_scan_fn(
    u_bf, d_bf, A, B_bf, C_bf, D_, z=z_bf, delta_bias=delta_bias, delta_softplus=True
)

diff_bf = (out_cuda_bf.float() - out_ref_bf).abs()
max_abs_bf = diff_bf.max().item()
abs_max_bf = out_ref_bf.abs().max().item()
max_rel_bf = (diff_bf / (out_ref_bf.abs() + 1e-8)).max().item()
print(f'(b) BF16 inputs: max_abs_err={max_abs_bf:.6e}  max_rel_err={max_rel_bf:.6e}  output_abs_max={abs_max_bf:.4f}')
print('(b) No assert — tolerances set in Phase B')
"

echo "=== Verification: ncu can profile selective_scan_fn ==="
python -c "
import pathlib
pathlib.Path('/tmp/ncu_test.py').write_text('''
import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

torch.manual_seed(0)
B, D, L, N = 2, 64, 128, 16
u     = torch.randn(B, D, L, device=\"cuda\", dtype=torch.bfloat16)
delta = torch.randn(B, D, L, device=\"cuda\", dtype=torch.bfloat16)
A     = -torch.rand(D, N, device=\"cuda\", dtype=torch.float32)
B_    = torch.randn(B, N, L, device=\"cuda\", dtype=torch.bfloat16)
C     = torch.randn(B, N, L, device=\"cuda\", dtype=torch.bfloat16)
D_    = torch.randn(D, device=\"cuda\", dtype=torch.float32)
z     = torch.randn(B, D, L, device=\"cuda\", dtype=torch.bfloat16)
db    = torch.randn(D, device=\"cuda\", dtype=torch.float32)

for _ in range(3):
    selective_scan_fn(u, delta, A, B_, C, D_, z=z, delta_bias=db, delta_softplus=True)
torch.cuda.synchronize()
print(\"ncu test script done\")
''')
print('wrote /tmp/ncu_test.py')
"

$NCU --target-processes all --launch-count 1 --launch-skip 2 \
    python /tmp/ncu_test.py 2>&1 | tail -20

echo "=== pip freeze ==="
pip freeze

echo "=== conda env export ==="
conda env export

echo "=== Done ==="
