"""Reference implementations for selective scan baseline measurements."""

import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref


def make_inputs(B, D, L, N, dtype=torch.bfloat16, device="cuda", seed=42):
    """Create standard test inputs. BF16 for u/delta/B/C/z, FP32 for A/D/delta_bias."""
    g = torch.Generator(device=device).manual_seed(seed)
    u = torch.randn(B, D, L, device=device, dtype=dtype, generator=g)
    delta = torch.randn(B, D, L, device=device, dtype=dtype, generator=g)
    A = -torch.rand(D, N, device=device, dtype=torch.float32, generator=g)
    B_mat = torch.randn(B, N, L, device=device, dtype=dtype, generator=g)
    C = torch.randn(B, N, L, device=device, dtype=dtype, generator=g)
    D_vec = torch.randn(D, device=device, dtype=torch.float32, generator=g)
    z = torch.randn(B, D, L, device=device, dtype=dtype, generator=g)
    delta_bias = torch.randn(D, device=device, dtype=torch.float32, generator=g)
    return u, delta, A, B_mat, C, D_vec, z, delta_bias


def run_ref_fp32(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """selective_scan_ref in FP32 (correctness oracle)."""
    return selective_scan_ref(
        u.float(), delta.float(), A, B_mat.float(), C.float(), D_vec,
        z=z.float(), delta_bias=delta_bias, delta_softplus=True
    )


def run_ref_bf16(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """selective_scan_ref eager with BF16 inputs (upcast to FP32 internally)."""
    return selective_scan_ref(
        u.float(), delta.float(), A, B_mat.float(), C.float(), D_vec,
        z=z.float(), delta_bias=delta_bias, delta_softplus=True
    )


def run_ref_compiled(u, delta, A, B_mat, C, D_vec, z, delta_bias, _compiled_fn=[None]):
    """torch.compile'd selective_scan_ref."""
    if _compiled_fn[0] is None:
        _compiled_fn[0] = torch.compile(selective_scan_ref)
    return _compiled_fn[0](
        u.float(), delta.float(), A, B_mat.float(), C.float(), D_vec,
        z=z.float(), delta_bias=delta_bias, delta_softplus=True
    )


def run_cuda(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """mamba-ssm CUDA selective_scan_fn. The kernel to beat."""
    return selective_scan_fn(
        u, delta, A, B_mat, C, D_vec, z=z,
        delta_bias=delta_bias, delta_softplus=True
    )


IMPLS = {
    "ref_fp32": run_ref_fp32,
    "ref_bf16": run_ref_bf16,
    "ref_compiled": run_ref_compiled,
    "cuda": run_cuda,
}


def bytes_model(B, D, L, N, dtype=torch.bfloat16):
    """Minimum bytes transferred for selective scan forward."""
    elem = 2 if dtype == torch.bfloat16 else 4
    # u, delta, z, out: each B*D*L
    # B_mat, C: each B*N*L
    # A: D*N (FP32), D_vec: D (FP32)
    return (4 * B * D * L * elem +      # u, delta, z, out
            2 * B * N * L * elem +       # B, C
            D * N * 4 +                   # A (fp32)
            D * 4)                        # D (fp32)
