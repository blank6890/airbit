"""Tests for Phase 4a (Triton GPU kernel) & Phase 4b (Native C++20/pybind11 CPU SIMD kernel)."""

import pytest
import torch
import torch.nn as nn

from airbit.quant.littlebit_linear import LittleBitLinear
from airbit.quant.packer import pack_binary_matrix
from airbit.runtime import (
    benchmark_cpu_kernel,
    build_cpu_kernel,
    get_cpu_kernel_info,
    get_default_backend,
    get_runtime_status,
    get_triton_info,
    is_cpu_kernel_available,
    is_triton_available,
    packed_littlebit_forward,
    packed_littlebit_forward_cpu,
    packed_littlebit_forward_triton,
    set_default_backend,
    set_model_runtime_backend,
)
from airbit.runtime.triton_kernel import reference_tiled_packed_forward


def test_cpu_simd_kernel_builds_and_reports_isa() -> None:
    so_path = build_cpu_kernel(force=False)
    assert so_path.exists()
    assert is_cpu_kernel_available(auto_build=False)

    info = get_cpu_kernel_info(auto_build=False)
    assert info["available"] is True
    assert "scalar" in info["compiled_isa"]
    assert info["active_exact_isa"] in ("avx512f", "avx2", "neon", "scalar")


@pytest.mark.parametrize(
    "shape,in_f,out_f,rank,has_bias",
    [
        ((1, 64), 64, 48, 16, True),          # decode GEMV (M=1), aligned
        ((1, 96), 96, 80, 13, False),         # decode GEMV (M=1), unaligned rank (tail bits!)
        ((2, 3, 64), 64, 64, 32, True),       # 3D batch (M=6 -> 4-token tiling + 2 remainder)
        ((5, 73), 73, 55, 37, True),          # non-power-of-2 dims + unaligned rank
        ((16, 128), 128, 96, 64, False),      # prefill GEMM (M=16)
        ((1, 128), 128, 128, 7, True),        # tiny single-byte rank < 8
    ],
)
def test_cpu_simd_exact_parity_against_torch(
    shape: tuple[int, ...],
    in_f: int,
    out_f: int,
    rank: int,
    has_bias: bool,
) -> None:
    torch.manual_seed(in_f * 13 + out_f * 7 + rank)
    # Use Xavier-like scales matching real LLM LittleBitLinear layers
    x = torch.randn(*shape, dtype=torch.float32)
    v_packed = pack_binary_matrix(torch.randn(in_f, rank))
    u_packed = pack_binary_matrix(torch.randn(out_f, rank))
    s_v = torch.randn(in_f) * (1.0 / (in_f**0.5))
    s_l = torch.randn(rank) * (1.0 / (rank**0.5))
    s_u = torch.randn(out_f) * 0.5
    bias = torch.randn(out_f) * 0.1 if has_bias else None

    y_torch = packed_littlebit_forward(
        x, v_packed, u_packed, s_v, s_l, s_u, rank, bias=bias, backend="torch"
    )
    y_scalar = packed_littlebit_forward_cpu(
        x, v_packed, u_packed, s_v, s_l, s_u, rank, bias=bias, isa_override="scalar"
    )
    y_auto = packed_littlebit_forward_cpu(
        x, v_packed, u_packed, s_v, s_l, s_u, rank, bias=bias, isa_override="auto"
    )
    y_triton_ref = reference_tiled_packed_forward(
        x, v_packed, u_packed, s_v, s_l, s_u, rank, bias=bias, block_k=16, block_r=16
    )

    assert y_auto.shape == (*shape[:-1], out_f)
    assert torch.allclose(y_scalar, y_torch, atol=1e-5)
    assert torch.allclose(y_auto, y_torch, atol=1e-5)
    assert torch.allclose(y_triton_ref, y_torch, atol=1e-5)


def test_cpu_simd_bfloat16_and_zero_input_edge_cases() -> None:
    torch.manual_seed(42)
    orig = nn.Linear(128, 96, bias=True)
    lb, _ = LittleBitLinear.from_linear(orig, rank=32, itq_iters=10, storage_dtype=torch.bfloat16)
    lb.pack()

    # Non-zero bf16 forward matches torch reference within bf16 rounding
    x = torch.randn(2, 5, 128, dtype=torch.bfloat16)
    lb.runtime_backend = "torch"
    y_torch = lb(x)
    lb.runtime_backend = "cpu"
    y_cpu = lb(x)
    assert y_cpu.dtype == torch.bfloat16
    assert torch.allclose(y_cpu.float(), y_torch.float(), atol=5e-2, rtol=5e-2)

    # Zero input produces exact bias
    x_zero = torch.zeros(1, 128, dtype=torch.bfloat16)
    y_zero = lb(x_zero)
    assert torch.allclose(y_zero.float(), lb.bias.float().unsqueeze(0), atol=1e-3)


@pytest.mark.parametrize("batch_m,rank", [(1, 32), (1, 13), (7, 64), (7, 37)])
def test_avx_vnni_int8_kernel_accuracy(batch_m: int, rank: int) -> None:
    info = get_cpu_kernel_info(auto_build=True)
    if not info.get("has_avx_vnni"):
        pytest.skip("Host CPU does not support AVX-VNNI")

    torch.manual_seed(batch_m * 100 + rank)
    in_f, out_f = 128, 96
    x = torch.randn(batch_m, in_f, dtype=torch.float32)
    v_packed = pack_binary_matrix(torch.randn(in_f, rank))
    u_packed = pack_binary_matrix(torch.randn(out_f, rank))
    s_v = torch.randn(in_f) * 0.1
    s_l = torch.randn(rank) * 0.1
    s_u = torch.randn(out_f) * 0.5
    bias = torch.randn(out_f) * 0.05

    y_ref = packed_littlebit_forward(
        x, v_packed, u_packed, s_v, s_l, s_u, rank, bias=bias, backend="torch"
    )
    y_vnni = packed_littlebit_forward(
        x, v_packed, u_packed, s_v, s_l, s_u, rank, bias=bias, backend="cpu_vnni"
    )

    rel_err = float(((y_ref - y_vnni).norm() / y_ref.norm().clamp_min(1e-8)).item())
    cos_sim = float(torch.nn.functional.cosine_similarity(y_ref.flatten(), y_vnni.flatten(), dim=0).item())
    assert rel_err < 0.03
    assert cos_sim > 0.998


def test_runtime_dispatcher_and_microbenchmark() -> None:
    orig_backend = get_default_backend()
    try:
        assert set_default_backend("torch") == "torch"
        assert get_default_backend() == "torch"
        with pytest.raises(ValueError):
            set_default_backend("nonexistent")

        model = nn.Sequential(LittleBitLinear(64, 64, rank=16), LittleBitLinear(64, 32, rank=16))
        updated = set_model_runtime_backend(model, "cpu")
        assert updated == 2
        assert all(m.runtime_backend == "cpu" for m in model)

        status = get_runtime_status(auto_build_cpu=False)
        assert "triton" in status and "cpu_simd" in status
        assert status["cpu_simd"]["available"] is True

        bench = benchmark_cpu_kernel(in_features=256, out_features=256, rank=64, batch_tokens=1, iters=5, warmup=1)
        assert bench["native_available"] is True
        assert bench["simd_ms"] > 0 and bench["torch_ms"] > 0
        assert bench["rel_err"] < 1e-5
    finally:
        set_default_backend(orig_backend)


def test_triton_kernel_availability_and_cuda_parity() -> None:
    info = get_triton_info()
    assert "triton_installed" in info and "cuda_available" in info

    if not is_triton_available():
        x = torch.randn(1, 64)
        vp = pack_binary_matrix(torch.randn(64, 16))
        up = pack_binary_matrix(torch.randn(48, 16))
        with pytest.raises(RuntimeError, match="Triton"):
            packed_littlebit_forward_triton(
                x, vp, up, torch.ones(64), torch.ones(16), torch.ones(48), rank=16
            )
        return

    # If running on a CUDA GPU with Triton installed, verify both GEMV (M=1) and GEMM (M=20)
    for m_tokens in (1, 20):
        torch.manual_seed(m_tokens)
        in_f, out_f, rank = 128, 96, 37
        x = torch.randn(m_tokens, in_f, device="cuda", dtype=torch.float32)
        vp = pack_binary_matrix(torch.randn(in_f, rank, device="cuda"))
        up = pack_binary_matrix(torch.randn(out_f, rank, device="cuda"))
        sv = torch.randn(in_f, device="cuda") * 0.1
        sl = torch.randn(rank, device="cuda") * 0.1
        su = torch.randn(out_f, device="cuda") * 0.5
        bias = torch.randn(out_f, device="cuda") * 0.1

        y_ref = packed_littlebit_forward(x, vp, up, sv, sl, su, rank, bias=bias, backend="torch")
        y_tri = packed_littlebit_forward_triton(x, vp, up, sv, sl, su, rank, bias=bias)
        assert torch.allclose(y_tri, y_ref, atol=1e-4)
