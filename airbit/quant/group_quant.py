"""Mixed-precision 2/3/4-bit group-wise affine quantization (`GroupQuantLinear`) for AirBit-IQ."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

_SUPPORTED_BITS = (2, 3, 4)
_SCALE_FLOOR = 1e-6


@torch.no_grad()
def clamp_group_quant_scales_(module: nn.Module, min_scale: float = _SCALE_FLOOR) -> None:
    """Project all `GroupQuantLinear.scales` parameters in `module` onto `[min_scale, +inf)`."""
    for mod in module.modules():
        if isinstance(mod, GroupQuantLinear) and not mod.scales.is_meta:
            mod.scales.data.clamp_(min=min_scale)


def packed_row_bytes(in_features: int, bits: int) -> int:
    """Return the exact number of uint8 bytes per row needed to store `in_features` weights."""
    if bits not in _SUPPORTED_BITS:
        raise ValueError(f"Unsupported bits={bits}; expected one of {_SUPPORTED_BITS}")
    if in_features < 0:
        raise ValueError(f"in_features must be non-negative, got {in_features}")
    if bits == 4:
        return math.ceil(in_features / 2)
    if bits == 2:
        return math.ceil(in_features / 4)
    # bits == 3: 8 weights packed into 3 uint8 bytes (24 bits, zero wasted bits per 8-weight block)
    return math.ceil(in_features / 8) * 3


def pack_group_uint(q_int: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack a 2D matrix of unsigned integer codes in [0, 2^bits - 1] into compact uint8 bytes.

    Args:
        q_int: Tensor of shape ``(out_features, in_features)`` with values in ``[0, 2^bits - 1]``.
        bits: Bit-width in ``{2, 3, 4}``.

    Layouts:
        - ``bits=4``: 2 weights per uint8 byte (low nibble = even col, high nibble = odd col).
        - ``bits=2``: 4 weights per uint8 byte (little-endian shifts 0, 2, 4, 6).
        - ``bits=3``: 8 weights per 3 uint8 bytes (24-bit little-endian block, zero wasted bits/block).
    """
    if bits not in _SUPPORTED_BITS:
        raise ValueError(f"Unsupported bits={bits}; expected one of {_SUPPORTED_BITS}")
    if q_int.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(q_int.shape)}")

    out_features, in_features = q_int.shape
    qmax = (1 << bits) - 1
    if q_int.dtype == torch.uint8:
        q = q_int.clamp(max=qmax)
    else:
        q = q_int.to(torch.int64).clamp(0, qmax).to(torch.uint8)

    if in_features == 0:
        return torch.empty((out_features, 0), dtype=torch.uint8, device=q_int.device)

    if bits == 4:
        pad = (-in_features) % 2
        if pad > 0:
            q = F.pad(q, (0, pad), value=0)
        nbytes = (in_features + pad) // 2
        q_pairs = q.reshape(out_features, nbytes, 2)
        packed = q_pairs[..., 0] | (q_pairs[..., 1] << 4)
        return packed.contiguous()

    if bits == 2:
        pad = (-in_features) % 4
        if pad > 0:
            q = F.pad(q, (0, pad), value=0)
        nbytes = (in_features + pad) // 4
        q_quads = q.reshape(out_features, nbytes, 4)
        packed = (
            q_quads[..., 0]
            | (q_quads[..., 1] << 2)
            | (q_quads[..., 2] << 4)
            | (q_quads[..., 3] << 6)
        )
        return packed.contiguous()

    # bits == 3: pack each 8-weight block into 3 bytes (24 bits little-endian)
    pad = (-in_features) % 8
    if pad > 0:
        q = F.pad(q, (0, pad), value=0)
    nblocks = (in_features + pad) // 8
    q_blk = q.reshape(out_features, nblocks, 8).to(torch.int32)
    word24 = (
        q_blk[..., 0]
        | (q_blk[..., 1] << 3)
        | (q_blk[..., 2] << 6)
        | (q_blk[..., 3] << 9)
        | (q_blk[..., 4] << 12)
        | (q_blk[..., 5] << 15)
        | (q_blk[..., 6] << 18)
        | (q_blk[..., 7] << 21)
    )
    b0 = (word24 & 0xFF).to(torch.uint8)
    b1 = ((word24 >> 8) & 0xFF).to(torch.uint8)
    b2 = ((word24 >> 16) & 0xFF).to(torch.uint8)
    packed = torch.stack((b0, b1, b2), dim=-1).reshape(out_features, nblocks * 3)
    return packed.contiguous()


def unpack_group_uint(
    qweight: torch.Tensor,
    in_features: int,
    bits: int,
) -> torch.Tensor:
    """Unpack a uint8 bitstream back to uint8 codes in ``[0, 2^bits - 1]`` of shape ``(out_features, in_features)``."""
    if bits not in _SUPPORTED_BITS:
        raise ValueError(f"Unsupported bits={bits}; expected one of {_SUPPORTED_BITS}")
    if qweight.ndim != 2 or qweight.dtype != torch.uint8:
        raise ValueError(f"Expected 2D uint8 tensor, got {qweight.dtype} {tuple(qweight.shape)}")

    out_features, nbytes = qweight.shape
    expected = packed_row_bytes(in_features, bits)
    if nbytes != expected:
        raise ValueError(
            f"Expected {expected} bytes/row for in_features={in_features}, bits={bits}; got {nbytes}"
        )
    if in_features == 0:
        return torch.empty((out_features, 0), dtype=torch.uint8, device=qweight.device)

    if bits == 4:
        low = qweight & 0x0F
        high = (qweight >> 4) & 0x0F
        return torch.stack((low, high), dim=-1).reshape(out_features, nbytes * 2)[:, :in_features].contiguous()

    if bits == 2:
        shifts = torch.tensor([0, 2, 4, 6], device=qweight.device, dtype=torch.uint8)
        unpacked = ((qweight.unsqueeze(-1) >> shifts) & 0x03).reshape(out_features, nbytes * 4)
        return unpacked[:, :in_features].contiguous()

    # bits == 3
    nblocks = nbytes // 3
    qw = qweight.reshape(out_features, nblocks, 3).to(torch.int32)
    word24 = qw[..., 0] | (qw[..., 1] << 8) | (qw[..., 2] << 16)
    shifts = torch.tensor([0, 3, 6, 9, 12, 15, 18, 21], device=qweight.device, dtype=torch.int32)
    unpacked = ((word24.unsqueeze(-1) >> shifts) & 0x07).to(torch.uint8)
    return unpacked.reshape(out_features, nblocks * 8)[:, :in_features].contiguous()


def _expand_group_param(param: torch.Tensor, group_size: int, in_features: int) -> torch.Tensor:
    """Expand a per-group parameter of shape ``(out_features, num_groups)`` to ``(out_features, in_features)``."""
    out_features, num_groups = param.shape
    return (
        param.unsqueeze(-1)
        .expand(out_features, num_groups, group_size)
        .reshape(out_features, num_groups * group_size)[:, :in_features]
    )


@dataclass
class GroupQuantInitResult:
    """Diagnostics returned by `GroupQuantLinear.from_linear`."""

    bits: int
    group_size: int
    rel_error: float
    weighted_rel_error: float


class GroupQuantLinear(nn.Module):
    """Drop-in replacement for `nn.Linear` using 2/3/4-bit group-wise asymmetric affine quantization.

    Supports two modes with exact numerical parity (``atol=1e-5`` in fp32):
      - QAT mode (``is_packed=False``): holds trainable shadow ``weight`` plus per-group
        ``scales`` and ``zeros`` (and optional ``bias`` and LoRA residual ``lora_a``/``lora_b``).
      - Packed mode (``is_packed=True``): frees float ``weight`` and stores bit-packed ``qweight``
        uint8 buffer, dispatching to fused Triton CUDA kernels when available or vectorized
        PyTorch unpack + ``F.linear``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int = 4,
        group_size: int = 64,
        bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
        runtime_backend: str | None = None,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
    ) -> None:
        super().__init__()
        if bits not in _SUPPORTED_BITS:
            raise ValueError(f"Unsupported bits={bits}; expected one of {_SUPPORTED_BITS}")
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"in_features and out_features must be positive, got ({in_features}, {out_features})"
            )
        if lora_rank < 0:
            raise ValueError(f"lora_rank must be non-negative, got {lora_rank}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.qmax = (1 << self.bits) - 1
        self.num_groups = math.ceil(self.in_features / self.group_size)
        self.is_packed = False
        self.runtime_backend = runtime_backend
        self.lora_rank = 0
        self.lora_alpha = 0.0

        factory = {"device": device, "dtype": dtype}
        self.weight: nn.Parameter | None = nn.Parameter(
            torch.empty((self.out_features, self.in_features), **factory)
        )
        self.scales = nn.Parameter(torch.ones((self.out_features, self.num_groups), **factory))
        self.zeros = nn.Parameter(torch.zeros((self.out_features, self.num_groups), **factory))

        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(self.out_features, **factory))
        else:
            self.register_parameter("bias", None)

        self.register_buffer("qweight", None, persistent=True)
        self.register_parameter("lora_a", None)
        self.register_parameter("lora_b", None)

        if lora_rank > 0:
            self.attach_lora(lora_rank, alpha=lora_alpha)

    def attach_lora(self, rank: int, alpha: float | None = None) -> "GroupQuantLinear":
        """Attach a zero-initialized-output LoRA residual adapter (Kaiming A, zero B)."""
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        dev = self.scales.device
        dt = self.scales.dtype
        self.lora_rank = int(rank)
        self.lora_alpha = float(alpha if alpha is not None else rank)

        lora_a = torch.empty((self.lora_rank, self.in_features), device=dev, dtype=dt)
        nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
        lora_b = torch.zeros((self.out_features, self.lora_rank), device=dev, dtype=dt)

        self.lora_a = nn.Parameter(lora_a)
        self.lora_b = nn.Parameter(lora_b)
        return self

    @property
    def effective_bpw(self) -> float:
        """Effective bits-per-weight including packed codes, FP16 scales/zeros, optional bias & LoRA."""
        num_weights = self.out_features * self.in_features
        if num_weights == 0:
            return 0.0
        code_bits = packed_row_bytes(self.in_features, self.bits) * 8 * self.out_features
        # 2 * 16-bit FP16/BF16 metadata values (scale + zero) per group
        group_meta_bits = 2 * 16 * self.out_features * self.num_groups
        bias_bits = 16 * self.out_features if self.bias is not None else 0
        lora_bits = (
            16 * self.lora_rank * (self.in_features + self.out_features)
            if (self.lora_rank > 0 and self.lora_a is not None and self.lora_b is not None)
            else 0
        )
        return (code_bits + group_meta_bits + bias_bits + lora_bits) / num_weights

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: int = 4,
        group_size: int = 64,
        act_importance: torch.Tensor | None = None,
        storage_dtype: torch.dtype = torch.bfloat16,
        runtime_backend: str | None = None,
        lora_rank: int = 0,
    ) -> tuple["GroupQuantLinear", GroupQuantInitResult]:
        """Convert an `nn.Linear` via vectorized per-group clipping-ratio search.

        When ``act_importance`` (shape ``(in_features,)``) is provided, minimizes the
        activation-weighted squared error ``sum_j I_j (w_j - w_hat_j)^2`` per group;
        otherwise minimizes unweighted group MSE.
        """
        if bits not in _SUPPORTED_BITS:
            raise ValueError(f"Unsupported bits={bits}; expected one of {_SUPPORTED_BITS}")
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")

        w_orig = linear.weight.detach()
        out_features, in_features = w_orig.shape
        dev = w_orig.device
        w_f = w_orig.to(dtype=torch.float32)

        num_groups = math.ceil(in_features / group_size)
        padded_in = num_groups * group_size
        pad = padded_in - in_features
        qmax = float((1 << bits) - 1)

        if act_importance is not None:
            if act_importance.ndim != 1 or act_importance.shape[0] != in_features:
                raise ValueError(
                    f"Expected act_importance of shape ({in_features},), got {tuple(act_importance.shape)}"
                )
            imp_vec = act_importance.detach().to(device=dev, dtype=torch.float32).clamp_min(0.0)
        else:
            imp_vec = torch.ones(in_features, device=dev, dtype=torch.float32)

        # Pad weights and importance cleanly so right-padded slots never distort min/max or error
        if pad > 0:
            w_pad = F.pad(w_f, (0, pad), value=0.0)
            imp_pad = F.pad(imp_vec, (0, pad), value=0.0)
            valid_1d = torch.zeros(padded_in, device=dev, dtype=torch.bool)
            valid_1d[:in_features] = True
        else:
            w_pad = w_f
            imp_pad = imp_vec
            valid_1d = None

        w_g = w_pad.reshape(out_features, num_groups, group_size)
        imp_g = imp_pad.reshape(1, num_groups, group_size)

        if valid_1d is not None:
            valid_g = valid_1d.reshape(1, num_groups, group_size)
            valid_f = valid_g.float()
            w_min = w_g.masked_fill(~valid_g, float("inf")).amin(dim=-1)
            w_max = w_g.masked_fill(~valid_g, float("-inf")).amax(dim=-1)
        else:
            valid_f = torch.ones((1, num_groups, group_size), device=dev, dtype=torch.float32)
            w_min = w_g.amin(dim=-1)
            w_max = w_g.amax(dim=-1)

        # Fall back to unweighted valid-lane weights on any dead group (imp_sum <= 1e-12)
        # so clipping search & WLS polish minimize unweighted MSE rather than picking p=0.70 on 0 error.
        imp_sum_raw = imp_g.sum(dim=-1, keepdim=True)  # (1, num_groups, 1)
        imp_eff = torch.where(imp_sum_raw > 1e-12, imp_g, valid_f)
        imp_sum = imp_eff.sum(dim=-1)  # (1, num_groups), guaranteed >= 1.0
        center = (w_g * imp_eff).sum(dim=-1) / imp_sum

        # Vectorized 12-step clipping-ratio grid search in [0.70, 1.00]
        ratios = torch.linspace(0.70, 1.00, 12, device=dev, dtype=torch.float32)
        best_err = torch.full((out_features, num_groups), float("inf"), device=dev, dtype=torch.float32)
        best_scale = torch.ones((out_features, num_groups), device=dev, dtype=torch.float32)
        best_zero = torch.zeros((out_features, num_groups), device=dev, dtype=torch.float32)

        for ratio in ratios:
            p = float(ratio.item())
            c_min = center + p * (w_min - center)
            c_max = center + p * (w_max - center)
            scale = ((c_max - c_min) / qmax).clamp_min(1e-8)
            zero = c_min

            q = ((w_g - zero.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp(0.0, qmax).round()
            w_hat = q * scale.unsqueeze(-1) + zero.unsqueeze(-1)
            err = ((w_g - w_hat).square() * imp_eff).sum(dim=-1)

            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, scale, best_scale)
            best_zero = torch.where(better, zero, best_zero)

        # One closed-form weighted least-squares (WLS) polish step for (scale, zero) per group,
        # accepted strictly where re-quantized activation-weighted error improves.
        q_best = ((w_g - best_zero.unsqueeze(-1)) / best_scale.unsqueeze(-1)).clamp(0.0, qmax).round()
        q_bar = (q_best * imp_eff).sum(dim=-1) / imp_sum
        w_bar = (w_g * imp_eff).sum(dim=-1) / imp_sum
        dq = q_best - q_bar.unsqueeze(-1)
        dw = w_g - w_bar.unsqueeze(-1)
        denom = (imp_eff * dq.square()).sum(dim=-1)
        numer = (imp_eff * dq * dw).sum(dim=-1)

        s_wls = torch.where(denom > 1e-12, numer / denom.clamp_min(1e-12), best_scale)
        z_wls = w_bar - s_wls * q_bar
        s_wls_safe = s_wls.clamp_min(1e-8)
        q_wls = ((w_g - z_wls.unsqueeze(-1)) / s_wls_safe.unsqueeze(-1)).clamp(0.0, qmax).round()
        w_hat_wls = q_wls * s_wls_safe.unsqueeze(-1) + z_wls.unsqueeze(-1)
        err_wls = ((w_g - w_hat_wls).square() * imp_eff).sum(dim=-1)

        accept_wls = (s_wls > 1e-8) & (denom > 1e-12) & (err_wls < best_err)
        best_scale = torch.where(accept_wls, s_wls_safe, best_scale)
        best_zero = torch.where(accept_wls, z_wls, best_zero)

        mod = cls(
            in_features=in_features,
            out_features=out_features,
            bits=bits,
            group_size=group_size,
            bias=linear.bias is not None,
            dtype=storage_dtype,
            device=dev,
            runtime_backend=runtime_backend,
            lora_rank=lora_rank,
        )
        assert mod.weight is not None
        mod.weight.copy_(w_orig.to(storage_dtype))
        mod.scales.copy_(best_scale.clamp_min(_SCALE_FLOOR).to(storage_dtype))
        mod.zeros.copy_(best_zero.to(storage_dtype))
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(storage_dtype))

        # Compute exact post-storage reconstruction diagnostics
        s_exp = _expand_group_param(mod.scales.float().clamp_min(_SCALE_FLOOR), group_size, in_features)
        z_exp = _expand_group_param(mod.zeros.float(), group_size, in_features)
        q_final = ((mod.weight.float() - z_exp) / s_exp).clamp(0.0, qmax).round()
        w_recon = q_final * s_exp + z_exp
        diff = w_f - w_recon

        rel_error = float((diff.norm() / w_f.norm().clamp_min(1e-8)).item())
        if act_importance is not None:
            imp_row = imp_vec.unsqueeze(0)
            w_num = torch.sqrt((diff.square() * imp_row).sum().clamp_min(0.0))
            w_den = torch.sqrt((w_f.square() * imp_row).sum()).clamp_min(1e-8)
            weighted_rel_error = float((w_num / w_den).item())
        else:
            weighted_rel_error = rel_error

        return mod, GroupQuantInitResult(
            bits=bits,
            group_size=group_size,
            rel_error=rel_error,
            weighted_rel_error=weighted_rel_error,
        )

    def _fake_quant_weight(self, compute_dtype: torch.dtype) -> torch.Tensor:
        """Return STE fake-quantized dense weight in `compute_dtype` with scales clamped >= `_SCALE_FLOOR`."""
        assert self.weight is not None
        scale = self.scales.float().clamp_min(_SCALE_FLOOR)
        s_exp = _expand_group_param(scale, self.group_size, self.in_features)
        z_exp = _expand_group_param(self.zeros.float(), self.group_size, self.in_features)
        # Detach scales/zeros inside rounding index so STE passes d/dw = 1 within [0, qmax]
        # while scales and zeros receive their exact affine dequantization gradients (q_int, 1).
        q_clamped = ((self.weight.float() - z_exp.detach()) / s_exp.detach()).clamp(
            0.0, float(self.qmax)
        )
        q_ste = q_clamped + (q_clamped.round() - q_clamped).detach()
        return (q_ste * s_exp + z_exp).to(compute_dtype)

    @torch.no_grad()
    def pack(self) -> "GroupQuantLinear":
        """Quantize shadow weight using current scales/zeros into uint8 `qweight` and free float weight."""
        if self.is_packed:
            return self
        assert self.weight is not None
        if not self.scales.is_meta:
            self.scales.data.clamp_(min=_SCALE_FLOOR)
        s_f = self.scales.detach().float().clamp_min(_SCALE_FLOOR)
        z_f = self.zeros.detach().float()
        s_exp = _expand_group_param(s_f, self.group_size, self.in_features)
        z_exp = _expand_group_param(z_f, self.group_size, self.in_features)

        w_clean = torch.nan_to_num(self.weight.detach().float(), nan=0.0)
        q_int = ((w_clean - z_exp) / s_exp).clamp(0.0, float(self.qmax)).round().to(torch.uint8)
        qweight = pack_group_uint(q_int, self.bits)

        self.register_buffer("qweight", qweight, persistent=True)
        self.register_parameter("weight", None)
        self.is_packed = True
        return self

    @torch.no_grad()
    def unpack_to_qat(self, dtype: torch.dtype | None = None) -> "GroupQuantLinear":
        """Restore float shadow weight parameter from packed `qweight`, `scales`, and `zeros`."""
        if not self.is_packed:
            return self
        assert self.qweight is not None
        target_dtype = dtype or self.scales.dtype
        q = unpack_group_uint(self.qweight, self.in_features, self.bits).to(torch.float32)
        s_exp = _expand_group_param(
            self.scales.detach().float().clamp_min(_SCALE_FLOOR), self.group_size, self.in_features
        )
        z_exp = _expand_group_param(self.zeros.detach().float(), self.group_size, self.in_features)
        w_restored = (q * s_exp + z_exp).to(target_dtype)

        self.weight = nn.Parameter(w_restored)
        self.register_buffer("qweight", None, persistent=True)
        self.is_packed = False
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        compute_dtype = self.scales.dtype
        x_in = x.to(compute_dtype)
        bias = (
            None
            if self.bias is None
            else (self.bias if self.bias.dtype == compute_dtype else self.bias.to(compute_dtype))
        )

        if self.is_packed:
            assert self.qweight is not None
            from airbit.runtime.triton_kernel import (
                is_triton_available,
                packed_group_quant_forward_triton,
            )

            needs_base_grad = torch.is_grad_enabled() and (
                x.requires_grad
                or self.scales.requires_grad
                or self.zeros.requires_grad
                or (self.bias is not None and self.bias.requires_grad)
            )
            use_triton = (
                x_in.is_cuda
                and self.runtime_backend != "torch"
                and not needs_base_grad
                and is_triton_available()
            )
            if use_triton:
                out = packed_group_quant_forward_triton(
                    x_in,
                    qweight=self.qweight,
                    scales=self.scales,
                    zeros=self.zeros,
                    in_features=self.in_features,
                    bits=self.bits,
                    group_size=self.group_size,
                    bias=bias,
                )
            else:
                q = unpack_group_uint(self.qweight, self.in_features, self.bits).to(torch.float32)
                s_exp = _expand_group_param(
                    self.scales.float().clamp_min(_SCALE_FLOOR), self.group_size, self.in_features
                )
                z_exp = _expand_group_param(self.zeros.float(), self.group_size, self.in_features)
                w_hat = (q * s_exp + z_exp).to(compute_dtype)
                out = F.linear(x_in, w_hat, bias)
        else:
            w_hat = self._fake_quant_weight(compute_dtype)
            out = F.linear(x_in, w_hat, bias)

        if self.lora_rank > 0 and self.lora_a is not None and self.lora_b is not None:
            lora_scale = self.lora_alpha / self.lora_rank
            lora_out = F.linear(
                F.linear(x_in, self.lora_a.to(compute_dtype)),
                self.lora_b.to(compute_dtype),
            )
            out = out + lora_scale * lora_out

        return out.to(orig_dtype)

    def extra_repr(self) -> str:
        mode = "packed" if self.is_packed else "qat"
        lora_str = f", lora_rank={self.lora_rank}" if self.lora_rank > 0 else ""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, "
            f"bpw={self.effective_bpw:.3f}, mode={mode}{lora_str}"
        )
