"""Phase 4c: Layer-wise CPU-Offloaded AdamW optimizer for 27B-70B QAT on 12-16 GB GPUs.

Keeps ALL optimizer states (FP32 master weights, first/second moments, and gradient
accumulators) in CPU RAM (pinned when training on CUDA) so GPU optimizer VRAM is 0 bytes.

When `immediate_grad_offload=True` (default), PyTorch `post_accumulate_grad_hook`s transfer
each parameter's gradient to CPU as soon as its layer finishes backprop and immediately free
`param.grad` on the accelerator — keeping peak gradient VRAM bounded to O(1 layer).
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch
from torch.optim import Optimizer


class CPUOffloadAdamW(Optimizer):
    """Decoupled AdamW keeping FP32 master weights & moments on CPU with immediate grad offload."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 5e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        immediate_grad_offload: bool = True,
        pin_memory: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        # Deduplicate shared/tied parameters while preserving order
        seen: set[int] = set()
        unique_params: list[torch.nn.Parameter] = []
        for p in params:
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                unique_params.append(p)

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(unique_params, defaults)

        self.immediate_grad_offload = immediate_grad_offload
        self.use_pin_memory = bool(pin_memory and torch.cuda.is_available())
        self._hooks: list[Any] = []
        self._cpu_states: dict[int, dict[str, Any]] = {}
        self._param_order: list[torch.nn.Parameter] = []

        for group in self.param_groups:
            for p in group["params"]:
                self._init_param_cpu_state(p)
                self._param_order.append(p)

    def _alloc_cpu_f32(self, tensor: torch.Tensor, zero: bool = False) -> torch.Tensor:
        if zero:
            out = torch.zeros(tensor.shape, dtype=torch.float32, device="cpu")
        else:
            out = tensor.detach().to(device="cpu", dtype=torch.float32).clone()
        if self.use_pin_memory and tensor.is_cuda:
            out = out.pin_memory()
        return out

    def _init_param_cpu_state(self, p: torch.nn.Parameter) -> None:
        pid = id(p)
        state = {
            "step": 0,
            "master": self._alloc_cpu_f32(p, zero=False),
            "exp_avg": self._alloc_cpu_f32(p, zero=True),
            "exp_avg_sq": self._alloc_cpu_f32(p, zero=True),
            "grad_accum": self._alloc_cpu_f32(p, zero=True),
            "has_grad": False,
        }
        self._cpu_states[pid] = state

        if self.immediate_grad_offload and hasattr(p, "register_post_accumulate_grad_hook"):
            def _offload_hook(param: torch.Tensor) -> None:
                if param.grad is None:
                    return
                st = self._cpu_states.get(id(param))
                if st is None:
                    return
                g_cpu = param.grad.detach().to(device="cpu", dtype=torch.float32)
                if st["has_grad"]:
                    st["grad_accum"].add_(g_cpu)
                else:
                    st["grad_accum"].copy_(g_cpu)
                    st["has_grad"] = True
                # Immediately free accelerator gradient memory (O(1 layer) peak grad VRAM)
                param.grad = None

            self._hooks.append(p.register_post_accumulate_grad_hook(_offload_hook))

    def _flush_device_grads_to_cpu(self) -> None:
        """Move any non-hooked `p.grad` tensors onto CPU `grad_accum` and clear `p.grad`."""
        for p in self._param_order:
            if p.grad is None:
                continue
            st = self._cpu_states[id(p)]
            g_cpu = p.grad.detach().to(device="cpu", dtype=torch.float32)
            if st["has_grad"]:
                st["grad_accum"].add_(g_cpu)
            else:
                st["grad_accum"].copy_(g_cpu)
                st["has_grad"] = True
            p.grad = None

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float, norm_type: float = 2.0) -> float:
        """Compute and clip the global gradient norm directly on CPU-offloaded grad buffers."""
        self._flush_device_grads_to_cpu()
        norms: list[torch.Tensor] = []
        for p in self._param_order:
            st = self._cpu_states[id(p)]
            if st["has_grad"]:
                norms.append(torch.linalg.vector_norm(st["grad_accum"], ord=norm_type))
        if not norms:
            return 0.0
        total_norm = float(torch.linalg.vector_norm(torch.stack(norms), ord=norm_type).item())
        if max_norm > 0.0 and total_norm > max_norm:
            clip_coef = max_norm / (total_norm + 1e-6)
            for p in self._param_order:
                st = self._cpu_states[id(p)]
                if st["has_grad"]:
                    st["grad_accum"].mul_(clip_coef)
        return total_norm

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self._param_order:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
            st = self._cpu_states[id(p)]
            if st["has_grad"]:
                st["grad_accum"].zero_()
                st["has_grad"] = False

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Perform one decoupled FP32 AdamW update on CPU and stream updated weights back to device."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._flush_device_grads_to_cpu()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])

            for p in group["params"]:
                st = self._cpu_states[id(p)]
                if not st["has_grad"]:
                    continue

                g = st["grad_accum"]
                master = st["master"]
                exp_avg = st["exp_avg"]
                exp_avg_sq = st["exp_avg_sq"]

                st["step"] += 1
                step_num = st["step"]

                # Decoupled weight decay (AdamW)
                if weight_decay != 0.0:
                    master.mul_(1.0 - lr * weight_decay)

                # Update biased first & second raw moment estimates in FP32 on CPU
                exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                bias_correction1 = 1.0 - (beta1**step_num)
                bias_correction2 = 1.0 - (beta2**step_num)
                step_size = lr / bias_correction1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)

                master.addcdiv_(exp_avg, denom, value=-step_size)

                # Copy updated parameter back to accelerator one tensor at a time
                if p.device.type == "cpu" and p.dtype == torch.float32:
                    p.data.copy_(master)
                else:
                    p.data.copy_(master.to(dtype=p.dtype), non_blocking=p.is_cuda)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return loss

    def offload_stats(self) -> dict[str, Any]:
        """Return memory footprint breakdown of CPU-offloaded optimizer states."""
        total_params = 0
        cpu_bytes = 0
        max_step = 0
        for p in self._param_order:
            total_params += p.numel()
            st = self._cpu_states[id(p)]
            max_step = max(max_step, int(st["step"]))
            for key in ("master", "exp_avg", "exp_avg_sq", "grad_accum"):
                t = st[key]
                cpu_bytes += t.numel() * t.element_size()
        return {
            "num_offloaded_params": total_params,
            "offloaded_state_mb": round(cpu_bytes / (1024**2), 3),
            "gpu_optimizer_state_mb": 0.0,
            "immediate_grad_offload": self.immediate_grad_offload,
            "pin_memory": self.use_pin_memory,
            "step": max_step,
        }

    def state_dict(self) -> dict[str, Any]:
        states: dict[int, dict[str, Any]] = {}
        for idx, p in enumerate(self._param_order):
            st = self._cpu_states[id(p)]
            states[idx] = {
                "step": st["step"],
                "master": st["master"].cpu().clone(),
                "exp_avg": st["exp_avg"].cpu().clone(),
                "exp_avg_sq": st["exp_avg_sq"].cpu().clone(),
            }
        return {
            "state": states,
            "param_groups": [
                {k: v for k, v in g.items() if k != "params"} for g in self.param_groups
            ],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved_groups = state_dict.get("param_groups", [])
        for grp, saved in zip(self.param_groups, saved_groups):
            for k, v in saved.items():
                grp[k] = v

        saved_states = state_dict.get("state", {})
        for idx, p in enumerate(self._param_order):
            saved = saved_states.get(idx)
            if saved is None:
                continue
            st = self._cpu_states[id(p)]
            st["step"] = int(saved["step"])
            st["master"].copy_(saved["master"].to(dtype=torch.float32))
            st["exp_avg"].copy_(saved["exp_avg"].to(dtype=torch.float32))
            st["exp_avg_sq"].copy_(saved["exp_avg_sq"].to(dtype=torch.float32))
            p.data.copy_(st["master"].to(device=p.device, dtype=p.dtype))

    def close(self) -> None:
        """Detach all backward gradient-offload hooks cleanly."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
