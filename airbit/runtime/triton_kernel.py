"""Fused Triton GPU kernels for packed sub-1-bit LittleBitLinear inference on CUDA.

Executes the two-step factorized matmul directly from uint8 bit-packed U, V tensors in HBM:
  Step 1: H[m, r] = (sum_k (X[m, k] * s_v_row[k]) * Bin(V)[k, r]) * s_lat[r]
  Step 2: Y[m, o] = (sum_r H[m, r] * Bin(U)[o, r]) * s_u_row[o] + bias[o]

Bit-unpacking happens purely in SRAM/registers inside each Triton program without ever
materializing the dense (out_features x in_features) weight matrix or unpacked FP16/BF16
latent factor tensors in GPU global memory.

Uses dedicated GEMV kernels for small batch sizes (M < 16, autoregressive decode) and
tiled tensor-core GEMM (`tl.dot`) kernels for larger prefill batches (M >= 16).
"""

from __future__ import annotations

import math
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_IMPORTED = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_IMPORTED = False


def is_triton_available() -> bool:
    """Return True when both Triton and a CUDA GPU are available."""
    return bool(_TRITON_IMPORTED and torch.cuda.is_available())


def get_triton_info() -> dict[str, Any]:
    return {
        "triton_installed": _TRITON_IMPORTED,
        "triton_version": getattr(triton, "__version__", None) if _TRITON_IMPORTED else None,
        "cuda_available": torch.cuda.is_available(),
        "available": is_triton_available(),
    }


if _TRITON_IMPORTED:

    @triton.jit
    def _packed_step1_gemv_kernel(
        x_ptr,
        vp_ptr,
        sv_ptr,
        slat_ptr,
        h_ptr,
        in_features,
        rank,
        stride_xm,
        stride_xk,
        stride_vk,
        stride_vb,
        stride_hm,
        stride_hr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused decode GEMV for Step 1: H[m, r] = (sum_k X[m, k] * s_v[k] * Bin(V)[k, r]) * s_lat[r]."""
        pid_m = tl.program_id(0)
        pid_r = tl.program_id(1)

        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = offs_r < rank
        byte_idx = offs_r >> 3
        bit_shift = (offs_r & 7).to(tl.uint8)

        acc = tl.zeros((BLOCK_R,), dtype=tl.float32)

        for k0 in range(0, in_features, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < in_features

            x_val = tl.load(
                x_ptr + pid_m * stride_xm + offs_k * stride_xk,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            sv_val = tl.load(sv_ptr + offs_k, mask=k_mask, other=0.0).to(tl.float32)
            xs = x_val * sv_val  # (BLOCK_K,)

            vp = tl.load(
                vp_ptr + offs_k[:, None] * stride_vk + byte_idx[None, :] * stride_vb,
                mask=k_mask[:, None] & r_mask[None, :],
                other=0,
            )
            bits = (vp >> bit_shift[None, :]) & 1
            bv = bits.to(tl.float32) * 2.0 - 1.0
            acc += tl.sum(xs[:, None] * bv, axis=0)

        slat = tl.load(slat_ptr + offs_r, mask=r_mask, other=0.0).to(tl.float32)
        tl.store(h_ptr + pid_m * stride_hm + offs_r * stride_hr, acc * slat, mask=r_mask)

    @triton.jit
    def _packed_step1_gemm_kernel(
        x_ptr,
        vp_ptr,
        sv_ptr,
        slat_ptr,
        h_ptr,
        M,
        in_features,
        rank,
        stride_xm,
        stride_xk,
        stride_vk,
        stride_vb,
        stride_hm,
        stride_hr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused prefill GEMM for Step 1 using tiled in-register unpack + tl.dot."""
        pid_m = tl.program_id(0)
        pid_r = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        m_mask = offs_m < M
        r_mask = offs_r < rank
        byte_idx = offs_r >> 3
        bit_shift = (offs_r & 7).to(tl.uint8)

        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)

        for k0 in range(0, in_features, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < in_features

            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sv_tile = tl.load(sv_ptr + offs_k, mask=k_mask, other=0.0).to(tl.float32)
            xs = x_tile * sv_tile[None, :]  # (BLOCK_M, BLOCK_K)

            vp = tl.load(
                vp_ptr + offs_k[:, None] * stride_vk + byte_idx[None, :] * stride_vb,
                mask=k_mask[:, None] & r_mask[None, :],
                other=0,
            )
            bits = (vp >> bit_shift[None, :]) & 1
            bv = tl.where(bits != 0, 1.0, -1.0)
            acc = tl.dot(xs, bv, acc=acc, input_precision="ieee")

        slat = tl.load(slat_ptr + offs_r, mask=r_mask, other=0.0).to(tl.float32)
        out = acc * slat[None, :]
        tl.store(
            h_ptr + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr,
            out,
            mask=m_mask[:, None] & r_mask[None, :],
        )

    @triton.jit
    def _packed_step2_gemv_kernel(
        h_ptr,
        up_ptr,
        su_ptr,
        bias_ptr,
        y_ptr,
        out_features,
        rank,
        stride_hm,
        stride_hr,
        stride_uo,
        stride_ub,
        stride_ym,
        stride_yo,
        HAS_BIAS: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused decode GEMV for Step 2: Y[m, o] = (sum_r H[m, r] * Bin(U)[o, r]) * s_u[o] + bias[o]."""
        pid_m = tl.program_id(0)
        pid_o = tl.program_id(1)

        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        o_mask = offs_o < out_features
        acc = tl.zeros((BLOCK_O,), dtype=tl.float32)

        for r0 in range(0, rank, BLOCK_R):
            offs_r = r0 + tl.arange(0, BLOCK_R)
            r_mask = offs_r < rank
            byte_idx = offs_r >> 3
            bit_shift = (offs_r & 7).to(tl.uint8)

            h_val = tl.load(
                h_ptr + pid_m * stride_hm + offs_r * stride_hr,
                mask=r_mask,
                other=0.0,
            ).to(tl.float32)
            up = tl.load(
                up_ptr + offs_o[:, None] * stride_uo + byte_idx[None, :] * stride_ub,
                mask=o_mask[:, None] & r_mask[None, :],
                other=0,
            )
            bits = (up >> bit_shift[None, :]) & 1
            bu = bits.to(tl.float32) * 2.0 - 1.0
            acc += tl.sum(bu * h_val[None, :], axis=1)

        su = tl.load(su_ptr + offs_o, mask=o_mask, other=0.0).to(tl.float32)
        out = acc * su
        if HAS_BIAS:
            out = out + tl.load(bias_ptr + offs_o, mask=o_mask, other=0.0).to(tl.float32)
        tl.store(
            y_ptr + pid_m * stride_ym + offs_o * stride_yo,
            out.to(y_ptr.dtype.element_ty),
            mask=o_mask,
        )

    @triton.jit
    def _packed_step2_gemm_kernel(
        h_ptr,
        up_ptr,
        su_ptr,
        bias_ptr,
        y_ptr,
        M,
        out_features,
        rank,
        stride_hm,
        stride_hr,
        stride_uo,
        stride_ub,
        stride_ym,
        stride_yo,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_O: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused prefill GEMM for Step 2 using tiled in-register unpack + tl.dot."""
        pid_m = tl.program_id(0)
        pid_o = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_o = pid_o * BLOCK_O + tl.arange(0, BLOCK_O)
        m_mask = offs_m < M
        o_mask = offs_o < out_features

        acc = tl.zeros((BLOCK_M, BLOCK_O), dtype=tl.float32)

        for r0 in range(0, rank, BLOCK_R):
            offs_r = r0 + tl.arange(0, BLOCK_R)
            r_mask = offs_r < rank
            byte_idx = offs_r >> 3
            bit_shift = (offs_r & 7).to(tl.uint8)

            h_tile = tl.load(
                h_ptr + offs_m[:, None] * stride_hm + offs_r[None, :] * stride_hr,
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            # Load u_packed transposed as (BLOCK_R, BLOCK_O) for direct tl.dot(H, Bin(U)^T)
            up_t = tl.load(
                up_ptr + offs_o[None, :] * stride_uo + byte_idx[:, None] * stride_ub,
                mask=r_mask[:, None] & o_mask[None, :],
                other=0,
            )
            bits = (up_t >> bit_shift[:, None]) & 1
            bu_t = tl.where(bits != 0, 1.0, -1.0)
            acc = tl.dot(h_tile, bu_t, acc=acc, input_precision="ieee")

        su = tl.load(su_ptr + offs_o, mask=o_mask, other=0.0).to(tl.float32)
        out = acc * su[None, :]
        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_o, mask=o_mask, other=0.0).to(tl.float32)
            out = out + b[None, :]

        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_o[None, :] * stride_yo,
            out.to(y_ptr.dtype.element_ty),
            mask=m_mask[:, None] & o_mask[None, :],
        )


def packed_littlebit_forward_triton(
    x: torch.Tensor,
    v_packed: torch.Tensor,
    u_packed: torch.Tensor,
    s_v_row: torch.Tensor,
    s_lat: torch.Tensor,
    s_u_row: torch.Tensor,
    rank: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute fused Triton bit-unpack + low-rank GEMV/GEMM on CUDA."""
    if not is_triton_available():
        raise RuntimeError(
            "Triton GPU kernel requires CUDA and Triton (`pip install \"airbit[cuda]\"`)."
        )
    if not x.is_cuda:
        raise ValueError(f"Triton kernel requires CUDA input tensor, got {x.device}")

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

    x_2d = x.reshape(m_tokens, in_features)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    vp = v_packed if v_packed.is_contiguous() else v_packed.contiguous()
    up = u_packed if u_packed.is_contiguous() else u_packed.contiguous()
    sv = s_v_row if s_v_row.is_contiguous() else s_v_row.contiguous()
    sl = s_lat if s_lat.is_contiguous() else s_lat.contiguous()
    su = s_u_row if s_u_row.is_contiguous() else s_u_row.contiguous()
    has_bias = bias is not None
    bias_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else su

    hidden = torch.empty((m_tokens, rank), device=x.device, dtype=torch.float32)
    out = torch.empty((m_tokens, out_features), device=x.device, dtype=orig_dtype)

    if m_tokens < 16:
        # Decode-optimized GEMV path: smaller output tiles + num_warps=2 improve SM occupancy on small ranks
        block_k = 128
        block_r1 = 32
        grid1 = (m_tokens, triton.cdiv(rank, block_r1))
        _packed_step1_gemv_kernel[grid1](
            x_2d,
            vp,
            sv,
            sl,
            hidden,
            in_features,
            rank,
            x_2d.stride(0),
            x_2d.stride(1),
            vp.stride(0),
            vp.stride(1),
            hidden.stride(0),
            hidden.stride(1),
            BLOCK_K=block_k,
            BLOCK_R=block_r1,
            num_warps=2,
        )

        block_o = 32
        block_r2 = 64
        grid2 = (m_tokens, triton.cdiv(out_features, block_o))
        _packed_step2_gemv_kernel[grid2](
            hidden,
            up,
            su,
            bias_c,
            out,
            out_features,
            rank,
            hidden.stride(0),
            hidden.stride(1),
            up.stride(0),
            up.stride(1),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=has_bias,
            BLOCK_O=block_o,
            BLOCK_R=block_r2,
            num_warps=2,
        )
    else:
        # Prefill-optimized tiled GEMM path
        block_m = 32 if m_tokens >= 32 else 16
        block_k = 32
        block_r = 32
        grid1 = (triton.cdiv(m_tokens, block_m), triton.cdiv(rank, block_r))
        _packed_step1_gemm_kernel[grid1](
            x_2d,
            vp,
            sv,
            sl,
            hidden,
            m_tokens,
            in_features,
            rank,
            x_2d.stride(0),
            x_2d.stride(1),
            vp.stride(0),
            vp.stride(1),
            hidden.stride(0),
            hidden.stride(1),
            BLOCK_M=block_m,
            BLOCK_K=block_k,
            BLOCK_R=block_r,
        )

        block_o = 64
        grid2 = (triton.cdiv(m_tokens, block_m), triton.cdiv(out_features, block_o))
        _packed_step2_gemm_kernel[grid2](
            hidden,
            up,
            su,
            bias_c,
            out,
            m_tokens,
            out_features,
            rank,
            hidden.stride(0),
            hidden.stride(1),
            up.stride(0),
            up.stride(1),
            out.stride(0),
            out.stride(1),
            HAS_BIAS=has_bias,
            BLOCK_M=block_m,
            BLOCK_O=block_o,
            BLOCK_R=block_r,
        )

    return out.reshape(*orig_shape[:-1], out_features)


def reference_tiled_packed_forward(
    x: torch.Tensor,
    v_packed: torch.Tensor,
    u_packed: torch.Tensor,
    s_v_row: torch.Tensor,
    s_lat: torch.Tensor,
    s_u_row: torch.Tensor,
    rank: int,
    bias: torch.Tensor | None = None,
    block_k: int = 32,
    block_r: int = 32,
) -> torch.Tensor:
    """Pure-PyTorch tiled simulation matching the exact bit-addressing & accumulation of the Triton kernels.

    Useful for unit testing the bit-tiling invariants on CPU-only machines.
    """
    orig_shape = x.shape
    orig_dtype = x.dtype
    in_features = orig_shape[-1]
    out_features = u_packed.shape[0]
    m_tokens = x.numel() // in_features
    if m_tokens == 0:
        return x.new_empty((*orig_shape[:-1], out_features))

    x_2d = x.reshape(m_tokens, in_features).float()
    sv = s_v_row.float()
    sl = s_lat.float()
    su = s_u_row.float()
    dev = x.device

    hidden = torch.zeros((m_tokens, rank), device=dev, dtype=torch.float32)
    for r0 in range(0, rank, block_r):
        r1 = min(rank, r0 + block_r)
        offs_r = torch.arange(r0, r1, device=dev, dtype=torch.long)
        byte_idx = offs_r >> 3
        bit_shift = (offs_r & 7).to(torch.uint8)
        acc = torch.zeros((m_tokens, r1 - r0), device=dev, dtype=torch.float32)
        for k0 in range(0, in_features, block_k):
            k1 = min(in_features, k0 + block_k)
            xs = x_2d[:, k0:k1] * sv[k0:k1].unsqueeze(0)
            vp_tile = v_packed[k0:k1, :][:, byte_idx]
            bits = (vp_tile >> bit_shift.unsqueeze(0)) & 1
            bv = torch.where(bits != 0, 1.0, -1.0)
            acc = acc + xs @ bv
        hidden[:, r0:r1] = acc * sl[r0:r1].unsqueeze(0)

    out = torch.zeros((m_tokens, out_features), device=dev, dtype=torch.float32)
    for r0 in range(0, rank, block_r):
        r1 = min(rank, r0 + block_r)
        offs_r = torch.arange(r0, r1, device=dev, dtype=torch.long)
        byte_idx = offs_r >> 3
        bit_shift = (offs_r & 7).to(torch.uint8)
        up_tile = u_packed[:, byte_idx]
        bits = (up_tile >> bit_shift.unsqueeze(0)) & 1
        bu = torch.where(bits != 0, 1.0, -1.0)
        out = out + hidden[:, r0:r1] @ bu.T

    out = out * su.unsqueeze(0)
    if bias is not None:
        out = out + bias.float().unsqueeze(0)
    return out.reshape(*orig_shape[:-1], out_features).to(dtype=orig_dtype)
