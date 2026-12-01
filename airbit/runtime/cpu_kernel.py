"""Native C++20/pybind11 CPU SIMD kernel builder and wrapper for packed LittleBitLinear."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import torch

_CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "packed_gemv.cpp"
_MODULE_NAME = "_airbit_cpu_simd"

_LOCK = threading.Lock()
_LOADED_MOD: Any | None = None
_LOAD_ATTEMPTED: bool = False
_LAST_BUILD_ERROR: str | None = None


def _get_build_dir() -> Path:
    """Return a writable directory for caching the compiled SIMD shared library."""
    local_dir = Path(__file__).resolve().parent / "_build"
    try:
        local_dir.mkdir(parents=True, exist_ok=True)
        probe = local_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return local_dir
    except OSError:
        fallback = Path(os.environ.get("AIRBIT_KERNEL_CACHE", Path.home() / ".cache" / "airbit" / "kernels"))
        try:
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
        except OSError:
            tmp = Path(tempfile.gettempdir()) / "airbit_kernels"
            tmp.mkdir(parents=True, exist_ok=True)
            return tmp


def _find_cxx_compiler() -> str | None:
    env_cxx = os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return env_cxx
    for cand in ("g++", "clang++", "c++"):
        path = shutil.which(cand)
        if path:
            return path
    return None


def _source_cache_key() -> str:
    h = hashlib.sha256()
    h.update(_CSRC_PATH.read_bytes())
    h.update(sys.version.encode("utf-8"))
    h.update(platform.machine().encode("utf-8"))
    return h.hexdigest()[:12]


def _artifact_path() -> Path:
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    return _get_build_dir() / f"{_MODULE_NAME}_{_source_cache_key()}{ext_suffix}"


def _load_shared_module(so_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_cpu_kernel(force: bool = False) -> Path:
    """Compile the C++20/pybind11 SIMD packed GEMV kernel and return the `.so` path."""
    global _LOADED_MOD, _LOAD_ATTEMPTED, _LAST_BUILD_ERROR

    with _LOCK:
        if not _CSRC_PATH.exists():
            raise FileNotFoundError(f"Missing C++ kernel source: {_CSRC_PATH}")

        so_path = _artifact_path()
        if so_path.exists() and not force:
            _LOADED_MOD = _load_shared_module(so_path)
            _LOAD_ATTEMPTED = True
            _LAST_BUILD_ERROR = None
            return so_path

        compiler = _find_cxx_compiler()
        if compiler is None:
            raise RuntimeError("No C++20 compiler (g++ / clang++) found in PATH.")

        try:
            import pybind11
        except ImportError as exc:
            raise RuntimeError(
                'pybind11 is required to compile the native CPU SIMD kernel. Install with: pip install "airbit[native]"'
            ) from exc

        py_inc = sysconfig.get_path("include")
        pb_inc = pybind11.get_include()
        if not py_inc:
            raise RuntimeError("Could not resolve Python include directory via sysconfig.")

        base_cmd = [
            compiler,
            "-O3",
            "-std=c++20",
            "-shared",
            "-fPIC",
            f"-I{py_inc}",
            f"-I{pb_inc}",
            str(_CSRC_PATH),
        ]
        if sys.platform == "darwin":
            base_cmd.extend(["-undefined", "dynamic_lookup"])

        so_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = so_path.with_name(f".{so_path.name}.{os.getpid()}.tmp")

        # Try with OpenMP first; fall back cleanly if OpenMP runtime/headers are unavailable (e.g. Apple Clang)
        attempts = [
            [*base_cmd, "-fopenmp", "-o", str(tmp_out)],
            [*base_cmd, "-o", str(tmp_out)],
        ]
        last_err = ""
        compiled = False
        for cmd in attempts:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and tmp_out.exists():
                compiled = True
                break
            last_err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            tmp_out.unlink(missing_ok=True)

        if not compiled:
            _LAST_BUILD_ERROR = last_err
            raise RuntimeError(f"Failed to compile AirBit C++20 SIMD kernel:\n{last_err}")

        os.replace(tmp_out, so_path)
        _LOADED_MOD = _load_shared_module(so_path)
        _LOAD_ATTEMPTED = True
        _LAST_BUILD_ERROR = None
        return so_path


def _ensure_loaded(auto_build: bool = True) -> Any | None:
    global _LOADED_MOD, _LOAD_ATTEMPTED, _LAST_BUILD_ERROR

    if _LOADED_MOD is not None:
        return _LOADED_MOD
    if _LOAD_ATTEMPTED:
        return None

    with _LOCK:
        if _LOADED_MOD is not None:
            return _LOADED_MOD
        if _LOAD_ATTEMPTED:
            return None

        so_path = _artifact_path()
        if so_path.exists():
            try:
                _LOADED_MOD = _load_shared_module(so_path)
                _LOAD_ATTEMPTED = True
                _LAST_BUILD_ERROR = None
                return _LOADED_MOD
            except Exception as exc:
                _LAST_BUILD_ERROR = str(exc)

        _LOAD_ATTEMPTED = True

    if auto_build and os.environ.get("AIRBIT_DISABLE_AUTO_BUILD", "0") != "1":
        try:
            build_cpu_kernel(force=False)
            return _LOADED_MOD
        except Exception as exc:
            _LAST_BUILD_ERROR = str(exc)
            return None
    return None


def is_cpu_kernel_available(auto_build: bool = True) -> bool:
    """Return True if the compiled C++20/pybind11 SIMD extension is loaded and ready."""
    return _ensure_loaded(auto_build=auto_build) is not None


def get_cpu_kernel_info(auto_build: bool = False) -> dict[str, Any]:
    """Inspect native CPU SIMD kernel compilation and runtime ISA status."""
    mod = _ensure_loaded(auto_build=auto_build)
    if mod is None:
        return {
            "available": False,
            "compiler": _find_cxx_compiler(),
            "artifact_path": str(_artifact_path()),
            "last_error": _LAST_BUILD_ERROR,
        }
    info = dict(mod.get_simd_info())
    info["available"] = True
    info["compiler"] = _find_cxx_compiler()
    info["artifact_path"] = str(_artifact_path())
    return info


def packed_littlebit_forward_cpu(
    x: torch.Tensor,
    v_packed: torch.Tensor,
    u_packed: torch.Tensor,
    s_v_row: torch.Tensor,
    s_lat: torch.Tensor,
    s_u_row: torch.Tensor,
    rank: int,
    bias: torch.Tensor | None = None,
    use_vnni_int8: bool = False,
    isa_override: str = "auto",
) -> torch.Tensor:
    """Run the fused C++20 SIMD packed LittleBitLinear forward pass on CPU without unpacking U or V."""
    mod = _ensure_loaded(auto_build=True)
    if mod is None:
        raise RuntimeError(f"Native CPU SIMD kernel unavailable: {_LAST_BUILD_ERROR or 'not built'}")

    if x.device.type != "cpu":
        raise ValueError(f"CPU SIMD kernel requires CPU tensors, got {x.device}")

    orig_shape = x.shape
    orig_dtype = x.dtype
    in_features = orig_shape[-1]
    out_features = u_packed.shape[0]
    expected_bytes = math.ceil(rank / 8)

    if v_packed.shape != (in_features, expected_bytes) or v_packed.dtype != torch.uint8:
        raise ValueError(
            f"Expected v_packed uint8 {(in_features, expected_bytes)}, got {v_packed.dtype} {tuple(v_packed.shape)}"
        )
    if u_packed.shape != (out_features, expected_bytes) or u_packed.dtype != torch.uint8:
        raise ValueError(
            f"Expected u_packed uint8 {(out_features, expected_bytes)}, got {u_packed.dtype} {tuple(u_packed.shape)}"
        )

    m_tokens = x.numel() // in_features
    if m_tokens == 0:
        return x.new_empty((*orig_shape[:-1], out_features))

    # Keep u_packed & v_packed strictly uint8; only 1D scales & activations are passed as contiguous fp32
    x_f32 = x.reshape(m_tokens, in_features).to(dtype=torch.float32).contiguous()
    vp_c = v_packed.contiguous()
    up_c = u_packed.contiguous()
    sv_f32 = s_v_row.to(dtype=torch.float32).contiguous()
    sl_f32 = s_lat.to(dtype=torch.float32).contiguous()
    su_f32 = s_u_row.to(dtype=torch.float32).contiguous()
    bias_f32 = bias.to(dtype=torch.float32).contiguous() if bias is not None else None
    out_f32 = torch.empty((m_tokens, out_features), dtype=torch.float32, device="cpu")

    mod.packed_littlebit_forward_ptr(
        x_f32.data_ptr(),
        vp_c.data_ptr(),
        up_c.data_ptr(),
        sv_f32.data_ptr(),
        sl_f32.data_ptr(),
        su_f32.data_ptr(),
        bias_f32.data_ptr() if bias_f32 is not None else 0,
        out_f32.data_ptr(),
        m_tokens,
        in_features,
        out_features,
        rank,
        use_vnni_int8,
        isa_override,
    )
    return out_f32.reshape(*orig_shape[:-1], out_features).to(dtype=orig_dtype)


@torch.no_grad()
def benchmark_cpu_kernel(
    in_features: int = 2048,
    out_features: int = 2048,
    rank: int = 512,
    batch_tokens: int = 1,
    iters: int = 30,
    warmup: int = 5,
) -> dict[str, Any]:
    """Micro-benchmark PyTorch unpack vs Native C++20 SIMD (and AVX-VNNI if supported)."""
    from airbit.quant.packer import pack_binary_matrix, unpack_binary_matrix

    torch.manual_seed(0)
    x = torch.randn(batch_tokens, in_features, dtype=torch.float32)
    v_packed = pack_binary_matrix(torch.randn(in_features, rank))
    u_packed = pack_binary_matrix(torch.randn(out_features, rank))
    s_v = torch.randn(in_features)
    s_l = torch.randn(rank)
    s_u = torch.randn(out_features)
    bias = torch.randn(out_features)

    def run_torch() -> torch.Tensor:
        bv = unpack_binary_matrix(v_packed, rank, dtype=torch.float32)
        bu = unpack_binary_matrix(u_packed, rank, dtype=torch.float32)
        h = torch.matmul(x * s_v, bv) * s_l
        return torch.nn.functional.linear(h, bu) * s_u + bias

    for _ in range(warmup):
        y_ref = run_torch()
    t0 = time.perf_counter()
    for _ in range(iters):
        y_ref = run_torch()
    torch_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    results: dict[str, Any] = {
        "shape": {"M": batch_tokens, "in": in_features, "out": out_features, "rank": rank},
        "torch_ms": round(torch_ms, 3),
        "native_available": is_cpu_kernel_available(auto_build=True),
    }

    if results["native_available"]:
        info = get_cpu_kernel_info(auto_build=False)
        results["simd_info"] = info

        for _ in range(warmup):
            y_simd = packed_littlebit_forward_cpu(x, v_packed, u_packed, s_v, s_l, s_u, rank, bias)
        t0 = time.perf_counter()
        for _ in range(iters):
            y_simd = packed_littlebit_forward_cpu(x, v_packed, u_packed, s_v, s_l, s_u, rank, bias)
        simd_ms = ((time.perf_counter() - t0) / iters) * 1000.0
        max_abs_err = float((y_ref - y_simd).abs().max().item())
        rel_err_exact = float(((y_ref - y_simd).norm() / y_ref.norm().clamp_min(1e-8)).item())

        results["simd_ms"] = round(simd_ms, 3)
        results["speedup_vs_torch"] = round(torch_ms / max(simd_ms, 1e-6), 2)
        results["max_abs_err"] = max_abs_err
        results["rel_err"] = rel_err_exact

        if info.get("has_avx_vnni"):
            for _ in range(warmup):
                y_vnni = packed_littlebit_forward_cpu(
                    x, v_packed, u_packed, s_v, s_l, s_u, rank, bias, use_vnni_int8=True
                )
            t0 = time.perf_counter()
            for _ in range(iters):
                y_vnni = packed_littlebit_forward_cpu(
                    x, v_packed, u_packed, s_v, s_l, s_u, rank, bias, use_vnni_int8=True
                )
            vnni_ms = ((time.perf_counter() - t0) / iters) * 1000.0
            rel_err = float(
                ((y_ref - y_vnni).norm() / y_ref.norm().clamp_min(1e-8)).item()
            )
            results["vnni_ms"] = round(vnni_ms, 3)
            results["vnni_speedup_vs_torch"] = round(torch_ms / max(vnni_ms, 1e-6), 2)
            results["vnni_rel_err"] = round(rel_err, 5)

    return results
