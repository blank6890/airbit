"""Unified runtime kernel dispatcher for packed LittleBitLinear inference (Triton GPU + C++20 CPU SIMD)."""

from __future__ import annotations

import os
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from airbit.quant.packer import unpack_binary_matrix
from airbit.runtime.cpu_kernel import (
    benchmark_cpu_kernel,
    build_cpu_kernel,
    get_cpu_kernel_info,
    is_cpu_kernel_available,
    packed_littlebit_forward_cpu,
)
from airbit.runtime.triton_kernel import (
    get_triton_info,
    is_triton_available,
    packed_littlebit_forward_triton,
)

KernelBackend = Literal["auto", "torch", "triton", "cpu", "cpu_vnni"]
VALID_BACKENDS: tuple[str, ...] = ("auto", "torch", "triton", "cpu", "cpu_vnni")

_DEFAULT_BACKEND: str = os.environ.get("AIRBIT_KERNEL_BACKEND", "auto").strip().lower()
if _DEFAULT_BACKEND not in VALID_BACKENDS:
    _DEFAULT_BACKEND = "auto"


def get_default_backend() -> str:
    """Return the global default runtime backend for packed LittleBitLinear layers."""
    return _DEFAULT_BACKEND


def set_default_backend(backend: str) -> str:
    """Set the global default runtime backend (`auto | torch | triton | cpu | cpu_vnni`)."""
    global _DEFAULT_BACKEND
    normalized = backend.strip().lower()
    if normalized not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}. Expected one of {VALID_BACKENDS}.")
    _DEFAULT_BACKEND = normalized
    return _DEFAULT_BACKEND


def set_model_runtime_backend(model: nn.Module, backend: str) -> int:
    """Override the runtime backend on every LittleBitLinear layer in `model`. Returns updated count."""
    from airbit.quant.littlebit_linear import LittleBitLinear

    normalized = backend.strip().lower()
    if normalized not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}. Expected one of {VALID_BACKENDS}.")
    count = 0
    for sub in model.modules():
        if isinstance(sub, LittleBitLinear):
            sub.runtime_backend = normalized
            count += 1
    return count


def get_runtime_status(auto_build_cpu: bool = False) -> dict[str, Any]:
    """Return full status of GPU (Triton) and CPU (C++20 SIMD) packed inference runtimes."""
    cpu_info = get_cpu_kernel_info(auto_build=auto_build_cpu)
    triton_info = get_triton_info()
    if triton_info["available"]:
        recommended = "triton"
    elif cpu_info["available"]:
        recommended = "cpu"
    else:
        recommended = "torch"
    return {
        "default_backend": _DEFAULT_BACKEND,
        "recommended_backend": recommended,
        "triton": triton_info,
        "cpu_simd": cpu_info,
    }


def _packed_littlebit_forward_torch(
    x: torch.Tensor,
    v_packed: torch.Tensor,
    u_packed: torch.Tensor,
    s_v_row: torch.Tensor,
    s_lat: torch.Tensor,
    s_u_row: torch.Tensor,
    rank: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact two-step PyTorch reference fallback (never materializes dense W)."""
    orig_dtype = x.dtype
    compute_dtype = s_lat.dtype
    x_in = x.to(compute_dtype)
    b_v = unpack_binary_matrix(v_packed, rank, dtype=compute_dtype)
    b_u = unpack_binary_matrix(u_packed, rank, dtype=compute_dtype)
    x_scaled = x_in * s_v_row
    hidden = torch.matmul(x_scaled, b_v)
    hidden = hidden * s_lat
    out = F.linear(hidden, b_u)
    out = out * s_u_row
    if bias is not None:
        out = out + bias
    return out.to(orig_dtype)


def packed_littlebit_forward(
    x: torch.Tensor,
    v_packed: torch.Tensor,
    u_packed: torch.Tensor,
    s_v_row: torch.Tensor,
    s_lat: torch.Tensor,
    s_u_row: torch.Tensor,
    rank: int,
    bias: torch.Tensor | None = None,
    backend: str | None = None,
) -> torch.Tensor:
    """Dispatch packed LittleBitLinear forward pass to Triton GPU, C++20 CPU SIMD, or PyTorch fallback."""
    chosen = (backend or _DEFAULT_BACKEND).strip().lower()

    if chosen == "torch":
        return _packed_littlebit_forward_torch(x, v_packed, u_packed, s_v_row, s_lat, s_u_row, rank, bias)

    if chosen == "triton":
        return packed_littlebit_forward_triton(x, v_packed, u_packed, s_v_row, s_lat, s_u_row, rank, bias)

    if chosen == "cpu":
        return packed_littlebit_forward_cpu(
            x, v_packed, u_packed, s_v_row, s_lat, s_u_row, rank, bias, use_vnni_int8=False
        )

    if chosen == "cpu_vnni":
        return packed_littlebit_forward_cpu(
            x, v_packed, u_packed, s_v_row, s_lat, s_u_row, rank, bias, use_vnni_int8=True
        )

    if chosen == "auto":
        if x.is_cuda and is_triton_available():
            return packed_littlebit_forward_triton(
                x, v_packed, u_packed, s_v_row, s_lat, s_u_row, rank, bias
            )
        if x.device.type == "cpu" and is_cpu_kernel_available(auto_build=True):
            return packed_littlebit_forward_cpu(
                x, v_packed, u_packed, s_v_row, s_lat, s_u_row, rank, bias, use_vnni_int8=False
            )
        return _packed_littlebit_forward_torch(x, v_packed, u_packed, s_v_row, s_lat, s_u_row, rank, bias)

    raise ValueError(f"Unsupported runtime backend: {chosen!r}")


__all__ = [
    "KernelBackend",
    "VALID_BACKENDS",
    "benchmark_cpu_kernel",
    "build_cpu_kernel",
    "get_cpu_kernel_info",
    "get_default_backend",
    "get_runtime_status",
    "get_triton_info",
    "is_cpu_kernel_available",
    "is_triton_available",
    "packed_littlebit_forward",
    "packed_littlebit_forward_cpu",
    "packed_littlebit_forward_triton",
    "set_default_backend",
    "set_model_runtime_backend",
]
