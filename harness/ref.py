"""Reference implementations for selective scan baseline measurements.

The FP32 reference (correctness oracle) chunks over batch and d_inner to avoid
materializing the B*D*L*N intermediate in selective_scan_ref. Channels d are
independent in selective scan, so chunking is exact.
"""

import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref

# Max bytes for the B_chunk*D_chunk*L*N*4 intermediate
_MAX_INTERMEDIATE_BYTES = 3 * 1024**3  # 3 GB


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


def _compute_d_chunk(B, D, L, N):
    """Compute D-chunk size so each chunk's intermediate fits in memory."""
    # Intermediate per element: B * D_chunk * L * N * 4 bytes (FP32 einsum)
    # Solve for D_chunk: B * D_chunk * L * N * 4 <= _MAX_INTERMEDIATE_BYTES
    if B * L * N * 4 == 0:
        return D
    max_d = _MAX_INTERMEDIATE_BYTES // (B * L * N * 4)
    return min(D, max(1, max_d))


def _needs_chunking(B, D, L, N):
    """Check if the full ref would exceed memory limit."""
    return B * D * L * N * 4 > _MAX_INTERMEDIATE_BYTES


def run_ref_fp32_chunked(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Chunked FP32 reference oracle. Exact because d channels are independent."""
    B, D, L = u.shape
    N = A.shape[1]

    if not _needs_chunking(B, D, L, N):
        return selective_scan_ref(
            u.float(), delta.float(), A, B_mat.float(), C.float(), D_vec,
            z=z.float(), delta_bias=delta_bias, delta_softplus=True
        )

    d_chunk = _compute_d_chunk(B, D, L, N)
    chunks = []
    for d_start in range(0, D, d_chunk):
        d_end = min(d_start + d_chunk, D)
        out_chunk = selective_scan_ref(
            u[:, d_start:d_end].float(),
            delta[:, d_start:d_end].float(),
            A[d_start:d_end],
            B_mat.float(),
            C.float(),
            D_vec[d_start:d_end],
            z=z[:, d_start:d_end].float(),
            delta_bias=delta_bias[d_start:d_end],
            delta_softplus=True,
        )
        chunks.append(out_chunk)
    return torch.cat(chunks, dim=1)


def run_ref_fp32(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """FP32 correctness oracle. Chunks automatically for large shapes."""
    return run_ref_fp32_chunked(u, delta, A, B_mat, C, D_vec, z, delta_bias)


def run_ref_unchunked(u, delta, A, B_mat, C, D_vec, z, delta_bias):
    """Unchunked FP32 ref. OOMs on large shapes. Used for timing baselines only."""
    return selective_scan_ref(
        u.float(), delta.float(), A, B_mat.float(), C.float(), D_vec,
        z=z.float(), delta_bias=delta_bias, delta_softplus=True
    )


def run_ref_compiled(u, delta, A, B_mat, C, D_vec, z, delta_bias, _compiled_fn=[None]):
    """torch.compile'd selective_scan_ref. OOMs on large shapes."""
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


def ref_will_oom(B, D, L, N):
    """Check if unchunked ref will OOM."""
    return _needs_chunking(B, D, L, N)


IMPLS = {
    "ref_fp32": run_ref_fp32,
    "ref_unchunked": run_ref_unchunked,
    "ref_compiled": run_ref_compiled,
    "cuda": run_cuda,
}


def bytes_model(B, D, L, N, dtype=torch.bfloat16):
    """Minimum bytes transferred for selective scan forward."""
    elem = 2 if dtype == torch.bfloat16 else 4
    return (4 * B * D * L * elem +      # u, delta, z, out
            2 * B * N * L * elem +       # B, C
            D * N * 4 +                   # A (fp32)
            D * 4)                        # D (fp32)


def flops_model(B, D, L, N):
    """Count FLOPs for fused selective scan forward (per PLAN.md fusion scope).

    Per (b,d,l,n) element in the inner loop:
      Discretization:
        softplus(delta) + delta_bias:  1 exp + 2 add + 1 cmp = ~4 FLOPs (per d,l)
        deltaA = exp(A * delta):       1 mul + 1 exp = ~2 FLOPs (per d,l,n)
        deltaB_u = delta * B * u:      2 mul (per d,l,n)
      Scan recurrence:
        x = deltaA * x + deltaB_u:     1 mul + 1 add (per d,l,n)
      Output:
        y += C * x:                    1 mul + 1 add (per d,l,n)
      D skip + z gate (per d,l):
        y += D * u:                    1 mul + 1 add
        out = y * silu(z):             1 exp + 1 add + 1 div + 1 mul = ~4 FLOPs

    Total per (b,d,l):
      softplus + bias: 4
      per n: deltaA(2) + deltaB_u(2) + scan(2) + C*x(2) = 8*N
      D skip(2) + z gate(4) = 6
    Total = B * D * L * (10 + 8*N)
    """
    return B * D * L * (10 + 8 * N)


def arithmetic_intensity(B, D, L, N, dtype=torch.bfloat16):
    """FLOP / byte ratio."""
    b = bytes_model(B, D, L, N, dtype)
    f = flops_model(B, D, L, N)
    return f / b if b > 0 else 0


def self_test_chunking():
    """Verify chunked ref == unchunked ref on a medium shape."""
    B, D, L, N = 2, 256, 512, 16
    inputs = make_inputs(B, D, L, N, seed=42)

    out_unchunked = run_ref_unchunked(*inputs)

    # Force chunking with a small limit
    old_limit = _MAX_INTERMEDIATE_BYTES
    import harness.ref as _self
    _self._MAX_INTERMEDIATE_BYTES = 1024  # force chunking
    out_chunked = run_ref_fp32_chunked(*inputs)
    _self._MAX_INTERMEDIATE_BYTES = old_limit

    diff = (out_chunked - out_unchunked).abs()
    max_abs = diff.max().item()
    ref_scale = out_unchunked.abs().max().item()
    normalized = max_abs / max(ref_scale, 1e-8)

    print(f"Chunking self-test: max_abs_err={max_abs:.6e}, output_scale={ref_scale:.4f}, "
          f"normalized={normalized:.6e}")
    assert normalized < 1e-6, f"Chunking not exact: {normalized}"
    print("Chunking self-test PASSED")
    return {"max_abs_err": max_abs, "output_scale": ref_scale, "normalized_err": normalized}


if __name__ == "__main__":
    self_test_chunking()
