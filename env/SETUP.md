# Environment Setup

## Pinned stack
- Python 3.11.18 (via mamba/conda-forge)
- torch 2.6.0+cu124 (from PyTorch cu124 index)
- triton 3.2.0
- mamba-ssm 2.2.4 (prebuilt wheel: cu12, torch2.6, cxx11abiFALSE)
- transformers 4.45.2 (pinned <4.46 for mamba-ssm 2.2.4 compat)
- No causal-conv1d (stretch goal only)

## Commands

```bash
# 1. Create conda env
eval "$(conda shell.bash hook)"
mamba create -y -n mamba-opt python=3.11
conda activate mamba-opt

# 2. Install torch
uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 3. Install mamba-ssm prebuilt wheel (no deps to avoid torch upgrade)
uv pip install --no-deps "https://github.com/state-spaces/mamba/releases/download/v2.2.4/mamba_ssm-2.2.4+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"

# 4. Install runtime deps with torch pinned
uv pip install -c env/constraints.txt \
    triton==3.2.0 einops packaging ninja numpy "transformers<4.46"
```

## Constraints file (env/constraints.txt)
```
torch==2.6.0
transformers<4.46
```

## Verification (run_id: 20261202-145659-setup-none)
- GPU: NVIDIA A10G, driver 580.126.20, CUDA 13.0
- torch.version.cuda: 12.4
- CXX11_ABI: False
- FP32 correctness: max_abs_err=7.6e-5, max_rel_err=2.4e-5
- BF16 correctness: max_abs_err=0.466, max_rel_err=4.3e-3, output_abs_max=130.5
- ncu profiling: works via /usr/local/cuda-13.0/bin/ncu

## Notes
- System nvcc is CUDA 13.0; torch uses cu124. No conflict at runtime (forward compat).
- For source builds, install conda cuda-toolkit 12.4 and set CUDA_HOME=$CONDA_PREFIX.
- Always call ncu by full path: /usr/local/cuda-13.0/bin/ncu
