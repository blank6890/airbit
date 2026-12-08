"""LittleBitLinear module: sub-1-bit factorized linear layer with SmoothSign STE and packed mode."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from airbit.core.config import compute_effective_bpw, solve_rank_for_bpw
from airbit.quant.packer import pack_binary_matrix, unpack_binary_matrix
from airbit.quant.svd_itq import LittleBitInitResult, initialize_littlebit_weights


class SmoothSignSTE(torch.autograd.Function):
    """Binary sign in forward pass, SmoothSign derivative in backward pass (LittleBit QAT)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.tau = tau
        s = torch.sign(x)
        return torch.where(s == 0, torch.ones_like(s), s)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        tau = ctx.tau
        # SmoothSign(x) = tanh(x / tau) -> d/dx = (1 / tau) * (1 - tanh(x / tau)^2)
        t = torch.tanh(x / tau)
        grad_x = grad_output * ((1.0 - t * t) / tau)
        return grad_x, None


class LittleBitLinear(nn.Module):
    """Drop-in replacement for nn.Linear using sub-1-bit low-rank binary latent factors.

    Computes y = ((x * s_v_row) @ Bin(V) * s_lat) @ Bin(U)^T * s_u_row + bias
    without ever materializing the dense (out_features x in_features) weight matrix.

    Supports two modes:
      - QAT mode (`is_packed=False`): holds trainable latent shadow weights `u_latent`, `v_latent`
        and multi-scale vectors `s_u_row`, `s_v_row`, `s_lat`.
      - Packed edge mode (`is_packed=True`): discards float latent shadows and keeps only
        uint8 bit-packed `u_packed`, `v_packed` buffers + FP16 scales.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool = False,
        smooth_tau: float = 1.0,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        runtime_backend: str | None = None,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
    ) -> None:
        super().__init__()
        if lora_rank < 0:
            raise ValueError(f"lora_rank must be >= 0, got {lora_rank}")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.smooth_tau = smooth_tau
        self.is_packed = False
        self.runtime_backend = runtime_backend
        self.lora_rank = 0
        self.lora_alpha = 0.0

        factory = {"device": device, "dtype": dtype}
        self.u_latent: nn.Parameter | None = nn.Parameter(torch.empty((out_features, rank), **factory))
        self.v_latent: nn.Parameter | None = nn.Parameter(torch.empty((in_features, rank), **factory))

        self.s_u_row = nn.Parameter(torch.ones(out_features, **factory))
        self.s_v_row = nn.Parameter(torch.ones(in_features, **factory))
        self.s_lat = nn.Parameter(torch.ones(rank, **factory))

        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(out_features, **factory))
        else:
            self.register_parameter("bias", None)

        self.register_parameter("lora_a", None)
        self.register_parameter("lora_b", None)

        # Packed buffers are registered as None until `.pack()` is called
        self.register_buffer("u_packed", None, persistent=True)
        self.register_buffer("v_packed", None, persistent=True)

        if lora_rank > 0:
            self.attach_lora(rank=lora_rank, alpha=lora_alpha)

    def attach_lora(self, rank: int, alpha: float | None = None) -> "LittleBitLinear":
        """Attach an FP16/BF16/FP32 LoRA residual adapter without altering initial outputs.

        `lora_a` has shape `(rank, in_features)` with Kaiming uniform initialization and
        `lora_b` has shape `(out_features, rank)` initialized to zeros so attaching preserves
        the layer's forward output identically.
        """
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")
        self.lora_rank = int(rank)
        self.lora_alpha = float(alpha) if alpha is not None else float(rank)
        dev = self.s_lat.device
        dt = self.s_lat.dtype

        lora_a = torch.empty((self.lora_rank, self.in_features), device=dev, dtype=dt)
        if not lora_a.is_meta:
            nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
        lora_b = torch.zeros((self.out_features, self.lora_rank), device=dev, dtype=dt)

        self.lora_a: nn.Parameter | None = nn.Parameter(lora_a)
        self.lora_b: nn.Parameter | None = nn.Parameter(lora_b)
        return self

    @property
    def effective_bpw(self) -> float:
        base = compute_effective_bpw(
            self.out_features,
            self.in_features,
            self.rank,
            scale_bits=16,
            include_bias=self.bias is not None,
        )
        if self.lora_rank > 0 and self.out_features > 0 and self.in_features > 0:
            lora_bits = 16 * self.lora_rank * (self.in_features + self.out_features)
            base += lora_bits / (self.out_features * self.in_features)
        return base

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        target_bpw: float = 0.5,
        rank: int | None = None,
        use_itq: bool = True,
        itq_iters: int = 50,
        svid_iters: int = 3,
        align_rank_to: int = 32,
        min_rank: int = 16,
        storage_dtype: torch.dtype = torch.bfloat16,
        seed: int = 42,
        act_importance: torch.Tensor | None = None,
        lora_rank: int = 0,
        lora_alpha: float | None = None,
    ) -> tuple["LittleBitLinear", LittleBitInitResult]:
        """Convert an existing nn.Linear into a LittleBit-2 initialized LittleBitLinear."""
        out_features, in_features = linear.weight.shape
        chosen_rank = rank or solve_rank_for_bpw(
            out_features=out_features,
            in_features=in_features,
            target_bpw=target_bpw,
            align_to=align_rank_to,
            min_rank=min_rank,
        )
        init = initialize_littlebit_weights(
            linear.weight,
            rank=chosen_rank,
            use_itq=use_itq,
            itq_iters=itq_iters,
            svid_iters=svid_iters,
            seed=seed,
            act_importance=act_importance,
        )
        mod = cls(
            in_features=in_features,
            out_features=out_features,
            rank=init.rank,
            bias=linear.bias is not None,
            dtype=storage_dtype,
            device=linear.weight.device,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
        with torch.no_grad():
            assert mod.u_latent is not None and mod.v_latent is not None
            mod.u_latent.copy_(init.u_latent.to(storage_dtype))
            mod.v_latent.copy_(init.v_latent.to(storage_dtype))
            mod.s_u_row.copy_(init.s_u_row.to(storage_dtype))
            mod.s_v_row.copy_(init.s_v_row.to(storage_dtype))
            mod.s_lat.copy_(init.s_lat.to(storage_dtype))
            if linear.bias is not None and mod.bias is not None:
                mod.bias.copy_(linear.bias.detach().to(storage_dtype))
        return mod, init

    @torch.no_grad()
    def pack(self) -> "LittleBitLinear":
        """Pack binary U, V into compact uint8 bitstreams and free float latent shadow weights."""
        if self.is_packed:
            return self
        assert self.u_latent is not None and self.v_latent is not None
        u_packed = pack_binary_matrix(self.u_latent.detach())
        v_packed = pack_binary_matrix(self.v_latent.detach())
        self.register_buffer("u_packed", u_packed, persistent=True)
        self.register_buffer("v_packed", v_packed, persistent=True)

        # Free shadow latent parameters to reclaim memory immediately
        self.register_parameter("u_latent", None)
        self.register_parameter("v_latent", None)
        self.is_packed = True
        return self

    @torch.no_grad()
    def unpack_to_qat(self, dtype: torch.dtype | None = None) -> "LittleBitLinear":
        """Restore float latent shadow parameters from packed bitstreams for further QAT."""
        if not self.is_packed:
            return self
        assert self.u_packed is not None and self.v_packed is not None
        target_dtype = dtype or self.s_lat.dtype
        u_bin = unpack_binary_matrix(self.u_packed, self.rank, dtype=target_dtype)
        v_bin = unpack_binary_matrix(self.v_packed, self.rank, dtype=target_dtype)
        self.u_latent = nn.Parameter(u_bin)
        self.v_latent = nn.Parameter(v_bin)
        self.register_buffer("u_packed", None, persistent=True)
        self.register_buffer("v_packed", None, persistent=True)
        self.is_packed = False
        return self

    def _apply_lora(self, x_in: torch.Tensor, out: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
        if self.lora_rank > 0 and self.lora_a is not None and self.lora_b is not None:
            lora_scale = self.lora_alpha / self.lora_rank
            lora_a = self.lora_a if self.lora_a.dtype == compute_dtype else self.lora_a.to(compute_dtype)
            lora_b = self.lora_b if self.lora_b.dtype == compute_dtype else self.lora_b.to(compute_dtype)
            out = out + lora_scale * F.linear(F.linear(x_in, lora_a), lora_b)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        compute_dtype = self.s_lat.dtype
        x_in = x.to(compute_dtype)

        if self.is_packed:
            assert self.u_packed is not None and self.v_packed is not None
            from airbit.runtime import packed_littlebit_forward

            needs_base_grad = torch.is_grad_enabled() and (
                x.requires_grad
                or self.s_v_row.requires_grad
                or self.s_lat.requires_grad
                or self.s_u_row.requires_grad
                or (self.bias is not None and self.bias.requires_grad)
            )
            effective_backend = "torch" if needs_base_grad else self.runtime_backend
            out = packed_littlebit_forward(
                x_in,
                v_packed=self.v_packed,
                u_packed=self.u_packed,
                s_v_row=self.s_v_row,
                s_lat=self.s_lat,
                s_u_row=self.s_u_row,
                rank=self.rank,
                bias=self.bias,
                backend=effective_backend,
            )
            out = self._apply_lora(x_in, out, compute_dtype)
            return out.to(orig_dtype)

        assert self.u_latent is not None and self.v_latent is not None
        b_v = SmoothSignSTE.apply(self.v_latent, self.smooth_tau)
        b_u = SmoothSignSTE.apply(self.u_latent, self.smooth_tau)

        # Two-step factorized matmul: never materializes dense (out_features x in_features)
        x_scaled = x_in * self.s_v_row
        hidden = torch.matmul(x_scaled, b_v)  # (..., rank)
        hidden = hidden * self.s_lat
        out = F.linear(hidden, b_u)  # (..., out_features)
        out = out * self.s_u_row
        if self.bias is not None:
            out = out + self.bias
        out = self._apply_lora(x_in, out, compute_dtype)
        return out.to(orig_dtype)

    def extra_repr(self) -> str:
        mode = "packed" if self.is_packed else "qat"
        lora_part = f", lora_rank={self.lora_rank}" if self.lora_rank > 0 else ""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, bpw={self.effective_bpw:.3f}, mode={mode}{lora_part}"
        )


def replace_linears_in_module(
    module: nn.Module,
    target_suffixes: tuple[str, ...],
    target_bpw: float = 0.5,
    use_itq: bool = True,
    itq_iters: int = 50,
    svid_iters: int = 3,
    align_rank_to: int = 32,
    min_rank: int = 16,
    storage_dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
    layer_imatrix: dict[str, torch.Tensor] | None = None,
    lora_rank: int = 0,
    lora_alpha: float | None = None,
) -> dict[str, LittleBitInitResult]:
    """Replace matching nn.Linear sub-modules in `module` with LittleBitLinear in-place."""
    stats: dict[str, LittleBitInitResult] = {}
    for suffix in target_suffixes:
        parts = suffix.split(".")
        parent = module
        found = True
        for part in parts[:-1]:
            if not hasattr(parent, part):
                found = False
                break
            parent = getattr(parent, part)
        if not found or not hasattr(parent, parts[-1]):
            continue
        child = getattr(parent, parts[-1])
        if not isinstance(child, nn.Linear):
            continue

        act_imp = layer_imatrix.get(suffix) if layer_imatrix is not None else None
        lb_layer, init_res = LittleBitLinear.from_linear(
            child,
            target_bpw=target_bpw,
            use_itq=use_itq,
            itq_iters=itq_iters,
            svid_iters=svid_iters,
            align_rank_to=align_rank_to,
            min_rank=min_rank,
            storage_dtype=storage_dtype,
            seed=seed,
            act_importance=act_imp,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
        setattr(parent, parts[-1], lb_layer)
        stats[suffix] = init_res
    return stats
