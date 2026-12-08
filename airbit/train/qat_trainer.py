"""Stage 4: End-to-end low-memory Quantization-Aware Training (QAT) using offline top-K logits."""

from __future__ import annotations

import contextlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from airbit.core.checkpoint import JobState
from airbit.core.config import QATConfig
from airbit.core.hardware import resolve_device, resolve_dtype
from airbit.io.logit_cache import iter_logit_cache_shards
from airbit.io.model_io import (
    _atomic_write_json,
    _copy_hf_metadata_files,
    _locate_model_layers,
    _try_get_nested_attr,
    get_manifest_layer_specs,
    load_airbit_causal_lm,
)
from airbit.io.streamer import evict_memory
from airbit.quant.group_quant import GroupQuantLinear, clamp_group_quant_scales_
from airbit.quant.littlebit_linear import LittleBitLinear
from airbit.quant.packer import save_layer_safetensors
from airbit.train.chunked_kl import chunked_topk_kd_loss
from airbit.train.cpu_offload_optim import CPUOffloadAdamW


def _get_backbone_and_head(model: nn.Module) -> tuple[nn.Module, nn.Linear]:
    """Return (transformer_backbone, lm_head) for Gemma 2, Gemma 3, Llama, Qwen."""
    if hasattr(model, "model") and hasattr(model, "lm_head"):
        return model.model, model.lm_head
    if hasattr(model, "language_model"):
        lm = model.language_model
        return lm.model, lm.lm_head
    raise AttributeError("Unable to locate backbone and lm_head on CausalLM model.")


def _configure_qat_trainability(
    model: nn.Module,
    cfg: QATConfig,
    manifest: dict[str, Any],
) -> int:
    """Apply `train_mode`, optional LoRA attachment, and `freeze_embeddings` to `model`.

    Mutates `manifest["layer_specs"]` in-place when LoRA adapters are attached so downstream
    packing and loading reconstruct the exact LoRA shapes. Returns trainable parameter count.
    """
    if cfg.train_mode not in ("full", "scales", "lora"):
        raise ValueError(
            f"Unsupported train_mode={cfg.train_mode!r}; expected one of ('full', 'scales', 'lora')"
        )

    backbone, lm_head = _get_backbone_and_head(model)
    layers = _locate_model_layers(model)
    layer_specs_map = get_manifest_layer_specs(manifest)

    attach_lora = cfg.train_mode == "lora" or (cfg.train_mode == "full" and cfg.lora_rank > 0)
    if attach_lora:
        eff_lora_rank = int(cfg.lora_rank) if cfg.lora_rank > 0 else 16
        for mod in model.modules():
            if isinstance(mod, (LittleBitLinear, GroupQuantLinear)) and mod.lora_rank == 0:
                mod.attach_lora(rank=eff_lora_rank)

        # Ensure layer_specs exists in manifest and records lora_rank/lora_alpha for every projection
        updated_specs: dict[str, dict[str, dict[str, Any]]] = {
            k: {s: dict(v) for s, v in specs.items()}
            for k, specs in layer_specs_map.items()
        }
        for layer_idx_str, specs in updated_specs.items():
            layer_mod = layers[int(layer_idx_str)]
            for suffix, spec in specs.items():
                sub = _try_get_nested_attr(layer_mod, suffix)
                if isinstance(sub, (LittleBitLinear, GroupQuantLinear)) and sub.lora_rank > 0:
                    spec["lora_rank"] = int(sub.lora_rank)
                    spec["lora_alpha"] = float(sub.lora_alpha)
        manifest["layer_specs"] = updated_specs
        manifest["lora_rank"] = eff_lora_rank

    if cfg.train_mode in ("scales", "lora"):
        for mod in model.modules():
            if isinstance(mod, LittleBitLinear):
                if mod.u_latent is not None:
                    mod.u_latent.requires_grad_(False)
                if mod.v_latent is not None:
                    mod.v_latent.requires_grad_(False)
            elif isinstance(mod, GroupQuantLinear):
                if mod.weight is not None:
                    mod.weight.requires_grad_(False)
                if cfg.train_mode == "lora":
                    # Classic QLoRA: keep quantized group scales/zeros frozen at LoRA LR
                    mod.scales.requires_grad_(False)
                    mod.zeros.requires_grad_(False)

    if cfg.freeze_embeddings:
        embed_mod = getattr(backbone, "embed_tokens", None)
        if embed_mod is not None:
            for p in embed_mod.parameters():
                p.requires_grad_(False)
        for p in lm_head.parameters():
            p.requires_grad_(False)
        norm_mod = getattr(backbone, "norm", None)
        if norm_mod is not None:
            for p in norm_mod.parameters():
                p.requires_grad_(False)

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable_count == 0:
        raise RuntimeError(
            f"No trainable parameters remain for train_mode={cfg.train_mode!r}, "
            f"freeze_embeddings={cfg.freeze_embeddings}."
        )
    return int(trainable_count)


def _prepare_amp_fp16_trainable_params(model: nn.Module) -> list[tuple[nn.Parameter, torch.dtype]]:
    """Promote only trainable floating-point parameters to FP32 for CUDA AMP FP16 GradScaler.

    Frozen parameters (e.g. embed_tokens, lm_head, final norm, and frozen base weights in
    `scales`/`lora` modes) remain in FP16 so VRAM stays minimal while `GradScaler.unscale_`
    only ever sees FP32 gradients.
    """
    promoted: list[tuple[nn.Parameter, torch.dtype]] = []
    seen: set[int] = set()
    for p in model.parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        if p.requires_grad and p.is_floating_point() and p.dtype != torch.float32:
            promoted.append((p, p.dtype))
            p.data = p.data.to(dtype=torch.float32)
    return promoted


def _restore_amp_fp16_param_dtypes(promoted: list[tuple[nn.Parameter, torch.dtype]]) -> None:
    """Cast promoted AMP master parameters back to their original storage dtype before saving."""
    for p, orig_dtype in promoted:
        p.data = p.data.to(dtype=orig_dtype)


def _build_optimizer(
    model: nn.Module,
    cfg: QATConfig,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, str]:
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.cpu_offload_optimizer:
        return (
            CPUOffloadAdamW(
                params,
                lr=cfg.lr,
                weight_decay=0.01,
                immediate_grad_offload=True,
                pin_memory=(device.type == "cuda"),
            ),
            "cpu_offload_adamw",
        )
    if cfg.use_8bit_adam and device.type == "cuda":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=cfg.lr, weight_decay=0.01), "adamw_8bit"
        except ImportError:
            pass
    return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.01), "adamw"


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: QATConfig,
) -> torch.optim.lr_scheduler.LambdaLR | None:
    if cfg.lr_schedule == "constant":
        return None
    if cfg.lr_schedule != "cosine":
        raise ValueError(
            f"Unsupported lr_schedule={cfg.lr_schedule!r}; expected 'cosine' or 'constant'"
        )

    total_steps = max(1, int(cfg.max_steps))
    warmup_steps = int(total_steps * max(0.0, cfg.warmup_ratio))
    if cfg.warmup_ratio > 0.0 and total_steps > 1 and warmup_steps == 0:
        warmup_steps = 1 if cfg.warmup_ratio * total_steps >= 0.5 else 0
    warmup_steps = min(warmup_steps, max(0, total_steps - 1))
    min_ratio = float(cfg.min_lr_ratio)

    def _lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(current_step - warmup_steps) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _compute_smooth_tau(step_idx: int, max_steps: int, tau_start: float, tau_end: float) -> float:
    if max_steps <= 1:
        return float(tau_start)
    frac = min(1.0, max(0.0, float(step_idx) / float(max_steps - 1)))
    return float(tau_start + frac * (tau_end - tau_start))


def _save_qat_student_layers(
    model: nn.Module,
    src_dir: Path,
    out_dir: Path,
    manifest: dict[str, Any],
    freeze_embeddings: bool = True,
) -> None:
    """Save trained QAT student back into AirBit's per-layer safetensors format."""
    layers = _locate_model_layers(model)
    (out_dir / "layers").mkdir(parents=True, exist_ok=True)
    layer_specs_map = get_manifest_layer_specs(manifest)
    for layer_idx_str in layer_specs_map.keys():
        idx = int(layer_idx_str)
        save_layer_safetensors(
            layers[idx].state_dict(),
            out_dir / "layers" / f"layer_{idx:04d}.safetensors",
        )

    src_aux = src_dir / "aux_weights.safetensors"
    dst_aux = out_dir / "aux_weights.safetensors"
    if freeze_embeddings and src_aux.exists():
        # Copy frozen auxiliary weights directly on disk to avoid a multi-GB CPU RAM spike
        if src_aux.resolve() != dst_aux.resolve():
            shutil.copy2(src_aux, dst_aux)
        return

    # Save updated aux weights directly from backbone/head modules without full model.state_dict()
    backbone, lm_head = _get_backbone_and_head(model)
    prefix = manifest.get("base_prefix", "model.")
    lm_head_prefix = f"{prefix.removesuffix('model.')}lm_head"
    aux_candidates: list[tuple[str, torch.Tensor]] = []

    embed_mod = getattr(backbone, "embed_tokens", None)
    if embed_mod is not None and getattr(embed_mod, "weight", None) is not None:
        aux_candidates.append((f"{prefix}embed_tokens.weight", embed_mod.weight))
    norm_mod = getattr(backbone, "norm", None)
    if norm_mod is not None and getattr(norm_mod, "weight", None) is not None:
        aux_candidates.append((f"{prefix}norm.weight", norm_mod.weight))
    if getattr(lm_head, "weight", None) is not None:
        aux_candidates.append((f"{lm_head_prefix}.weight", lm_head.weight))
    if getattr(lm_head, "bias", None) is not None:
        aux_candidates.append((f"{lm_head_prefix}.bias", lm_head.bias))

    aux_sd: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for k, t in aux_candidates:
        ptr = t.data_ptr()
        if ptr not in seen_ptrs:
            aux_sd[k] = t
            seen_ptrs.add(ptr)

    if aux_sd:
        save_layer_safetensors(aux_sd, dst_aux)
    elif src_aux.exists() and src_aux.resolve() != dst_aux.resolve():
        shutil.copy2(src_aux, dst_aux)


def run_offline_qat(
    cfg: QATConfig,
    on_step_done: Callable[[int, dict[str, float]], None] | None = None,
) -> dict[str, Any]:
    """Stage 4: Train AirBit student end-to-end against offline top-K teacher logit cache."""
    t0 = time.time()
    torch.manual_seed(cfg.seed)

    src_dir = Path(cfg.student_dir).resolve()
    out_dir = Path(cfg.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = resolve_device(cfg.device)
    dt = resolve_dtype(cfg.dtype, dev)

    manifest = json.loads((src_dir / "airbit_manifest.json").read_text(encoding="utf-8"))
    _copy_hf_metadata_files(src_dir, out_dir)
    job = JobState.load_or_create(out_dir, model_id=manifest.get("model_id", str(src_dir)), config=cfg.to_dict())

    model = load_airbit_causal_lm(src_dir, device=dev, dtype=dt, packed=False)
    trainable_params_count = _configure_qat_trainability(model, cfg, manifest)

    if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if cfg.freeze_embeddings and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    backbone, lm_head = _get_backbone_and_head(model)
    final_softcap = getattr(model.config, "final_logit_softcapping", None)

    use_amp_fp16 = (
        dev.type == "cuda"
        and (cfg.use_amp_fp16 or dt == torch.float16)
        and not cfg.cpu_offload_optimizer
    )
    promoted_amp_params = _prepare_amp_fp16_trainable_params(model) if use_amp_fp16 else []

    optimizer, optimizer_name = _build_optimizer(model, cfg, dev)
    scheduler = _build_lr_scheduler(optimizer, cfg)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    scaler = torch.amp.GradScaler("cuda") if use_amp_fp16 else None
    amp_ctx = (
        (lambda: torch.amp.autocast("cuda", dtype=torch.float16))
        if use_amp_fp16
        else contextlib.nullcontext
    )

    littlebit_mods = [m for m in model.modules() if isinstance(m, LittleBitLinear)]

    def _apply_smooth_tau(cur_step: int) -> float:
        tau = _compute_smooth_tau(cur_step, cfg.max_steps, cfg.tau_start, cfg.tau_end)
        for lb in littlebit_mods:
            lb.smooth_tau = tau
        return tau

    model.train()

    step = 0
    micro_step = 0
    current_tau = _apply_smooth_tau(0)
    loss_history: list[dict[str, float]] = []
    optimizer.zero_grad(set_to_none=True)

    def _clip_grads() -> None:
        if isinstance(optimizer, CPUOffloadAdamW):
            optimizer.clip_grad_norm_(1.0)
        else:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)

    def _optimizer_step_and_schedule() -> float:
        used_lr = float(optimizer.param_groups[0]["lr"])
        if scaler is not None:
            scaler.unscale_(optimizer)
            _clip_grads()
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            stepped = scaler.get_scale() >= scale_before
        else:
            _clip_grads()
            optimizer.step()
            stepped = True

        if stepped:
            clamp_group_quant_scales_(model)
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None and stepped:
            scheduler.step()
        return used_lr

    try:
        while step < cfg.max_steps:
            had_data = False
            for shard in iter_logit_cache_shards(cfg.logit_cache_dir):
                had_data = True
                num_seqs = shard.input_ids.shape[0]
                for start in range(0, num_seqs, cfg.batch_size):
                    if step >= cfg.max_steps:
                        break
                    inp = shard.input_ids[start : start + cfg.batch_size].to(device=dev, dtype=torch.long)
                    t_idx = shard.topk_indices[start : start + cfg.batch_size].to(device=dev)
                    t_logp = shard.topk_logprobs[start : start + cfg.batch_size].to(device=dev)

                    with amp_ctx():
                        backbone_out = backbone(input_ids=inp, use_cache=False)
                        hidden = backbone_out.last_hidden_state

                        loss, stats = chunked_topk_kd_loss(
                            hidden_states=hidden,
                            lm_head_weight=lm_head.weight,
                            lm_head_bias=lm_head.bias,
                            input_ids=inp,
                            teacher_topk_indices=t_idx,
                            teacher_topk_logprobs=t_logp,
                            chunk_size=cfg.chunk_size,
                            temperature=cfg.temperature,
                            kl_weight=cfg.kl_weight,
                            ce_weight=cfg.ce_weight,
                            final_logit_softcapping=final_softcap,
                            tail_bucket=cfg.kd_tail_bucket,
                        )

                    scaled_loss = loss / cfg.grad_accum_steps
                    if scaler is not None:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    micro_step += 1

                    if micro_step % cfg.grad_accum_steps == 0:
                        used_lr = _optimizer_step_and_schedule()
                        step += 1
                        step_stats = {
                            **stats,
                            "lr": used_lr,
                            "smooth_tau": round(current_tau, 5),
                        }
                        loss_history.append(step_stats)
                        if on_step_done:
                            on_step_done(step, step_stats)
                        if step >= cfg.max_steps:
                            break
                        current_tau = _apply_smooth_tau(step)
                if step >= cfg.max_steps:
                    break
            if not had_data:
                raise RuntimeError(f"No cached logit shards found in {cfg.logit_cache_dir}")

        # Flush any remaining accumulated micro-batches if max_steps was tiny
        if micro_step % cfg.grad_accum_steps != 0 and step == 0:
            used_lr = _optimizer_step_and_schedule()
            step += 1
            step_stats = {
                "loss": 0.0,
                "kl_loss": 0.0,
                "ce_loss": 0.0,
                "lr": used_lr,
                "smooth_tau": round(current_tau, 5),
            }
            loss_history.append(step_stats)

        offload_stats = optimizer.offload_stats() if isinstance(optimizer, CPUOffloadAdamW) else None
    finally:
        if isinstance(optimizer, CPUOffloadAdamW):
            optimizer.close()

    if promoted_amp_params:
        _restore_amp_fp16_param_dtypes(promoted_amp_params)

    _save_qat_student_layers(
        model,
        src_dir,
        out_dir,
        manifest,
        freeze_embeddings=cfg.freeze_embeddings,
    )

    summary: dict[str, Any] = {
        "steps": step,
        "optimizer": optimizer_name,
        "train_mode": cfg.train_mode,
        "freeze_embeddings": cfg.freeze_embeddings,
        "lr_schedule": cfg.lr_schedule,
        "use_grad_scaler": use_amp_fp16,
        "trainable_params": trainable_params_count,
        "initial_loss": round(loss_history[0]["loss"], 5) if loss_history else None,
        "final_loss": round(loss_history[-1]["loss"], 5) if loss_history else None,
        "final_lr": loss_history[-1]["lr"] if loss_history else cfg.lr,
        "final_smooth_tau": round(current_tau, 5),
        "elapsed_sec": round(time.time() - t0, 2),
        "output_dir": str(out_dir),
    }
    if offload_stats is not None:
        summary["cpu_offload_stats"] = offload_stats
    manifest["qat_summary"] = summary
    _atomic_write_json(out_dir / "airbit_manifest.json", manifest)
    job.mark_stage_completed("qat", summary=summary)
    evict_memory(model, optimizer)
    return summary
