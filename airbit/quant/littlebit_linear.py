"""LittleBitLinear module: sub-1-bit factorized linear layer with SmoothSign STE and packed mode."""

from __future__ import annotations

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
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.smooth_tau = smooth_tau
        self.is_packed = False
        self.runtime_backend = runtime_backend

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

        # Packed buffers are registered as None until `.pack()` is called
        self.register_buffer("u_packed", None, persistent=True)
        self.register_buffer("v_packed", None, persistent=True)

    @property
    def effective_bpw(self) -> float:
        return compute_effective_bpw(
            self.out_features,
            self.in_features,
            self.rank,
            scale_bits=16,
            include_bias=self.bias is not None,
        )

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
        )
        mod = cls(
            in_features=in_features,
            out_features=out_features,
            rank=init.rank,
            bias=linear.bias is not None,
            dtype=storage_dtype,
            device=linear.weight.device,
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        compute_dtype = self.s_lat.dtype
        x_in = x.to(compute_dtype)

        if self.is_packed:
            assert self.u_packed is not None and self.v_packed is not None
            from airbit.runtime import packed_littlebit_forward

            effective_backend = "torch" if (torch.is_grad_enabled() and x.requires_grad) else self.runtime_backend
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
        return out.to(orig_dtype)

    def extra_repr(self) -> str:
        mode = "packed" if self.is_packed else "qat"
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, bpw={self.effective_bpw:.3f}, mode={mode}"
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
        )
        setattr(parent, parts[-1], lb_layer)
        stats[suffix] = init_res
    return stats
