"""Stage 4: End-to-end low-memory Quantization-Aware Training (QAT) using offline top-K logits."""

from __future__ import annotations

import json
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
    _copy_hf_metadata_files,
    _locate_model_layers,
    load_airbit_causal_lm,
)
from airbit.io.streamer import evict_memory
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


def _save_qat_student_layers(model: nn.Module, src_dir: Path, out_dir: Path, manifest: dict[str, Any]) -> None:
    """Save trained QAT student back into AirBit's per-layer safetensors format."""
    layers = _locate_model_layers(model)
    (out_dir / "layers").mkdir(parents=True, exist_ok=True)
    for layer_idx_str in manifest["layer_ranks"].keys():
        idx = int(layer_idx_str)
        save_layer_safetensors(
            layers[idx].state_dict(),
            out_dir / "layers" / f"layer_{idx:04d}.safetensors",
        )

    # Save updated aux weights (embed_tokens, final norm, and lm_head only if not tied)
    prefix = manifest.get("base_prefix", "model.")
    full_sd = model.state_dict()
    embed_key = f"{prefix}embed_tokens.weight"
    norm_key = f"{prefix}norm.weight"
    aux_sd: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for k in (embed_key, norm_key, "lm_head.weight"):
        if k in full_sd:
            t = full_sd[k]
            ptr = t.data_ptr()
            if ptr not in seen_ptrs:
                aux_sd[k] = t
                seen_ptrs.add(ptr)
    if aux_sd:
        save_layer_safetensors(aux_sd, out_dir / "aux_weights.safetensors")
    elif (src_dir / "aux_weights.safetensors").exists():
        shutil.copy2(src_dir / "aux_weights.safetensors", out_dir / "aux_weights.safetensors")


def run_offline_qat(
    cfg: QATConfig,
    on_step_done: Callable[[int, dict[str, float]], None] | None = None,
) -> dict[str, Any]:
    """Stage 4: Train LittleBit student end-to-end against offline top-K teacher logit cache."""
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
    if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    backbone, lm_head = _get_backbone_and_head(model)
    final_softcap = getattr(model.config, "final_logit_softcapping", None)

    optimizer, optimizer_name = _build_optimizer(model, cfg, dev)
    model.train()

    step = 0
    micro_step = 0
    loss_history: list[dict[str, float]] = []
    optimizer.zero_grad(set_to_none=True)

    def _clip_grads() -> None:
        if isinstance(optimizer, CPUOffloadAdamW):
            optimizer.clip_grad_norm_(1.0)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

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

                    (loss / cfg.grad_accum_steps).backward()
                    micro_step += 1

                    if micro_step % cfg.grad_accum_steps == 0:
                        _clip_grads()
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        step += 1
                        loss_history.append(stats)
                        if on_step_done:
                            on_step_done(step, stats)
                        if step >= cfg.max_steps:
                            break
                if step >= cfg.max_steps:
                    break
            if not had_data:
                raise RuntimeError(f"No cached logit shards found in {cfg.logit_cache_dir}")

        # Flush any remaining accumulated micro-batches if max_steps was tiny
        if micro_step % cfg.grad_accum_steps != 0 and step == 0:
            _clip_grads()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

        offload_stats = optimizer.offload_stats() if isinstance(optimizer, CPUOffloadAdamW) else None
    finally:
        if isinstance(optimizer, CPUOffloadAdamW):
            optimizer.close()

    _save_qat_student_layers(model, src_dir, out_dir, manifest)

    summary: dict[str, Any] = {
        "steps": step,
        "optimizer": optimizer_name,
        "initial_loss": round(loss_history[0]["loss"], 5) if loss_history else None,
        "final_loss": round(loss_history[-1]["loss"], 5) if loss_history else None,
        "elapsed_sec": round(time.time() - t0, 2),
        "output_dir": str(out_dir),
    }
    if offload_stats is not None:
        summary["cpu_offload_stats"] = offload_stats
    manifest["qat_summary"] = summary
    (out_dir / "airbit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    job.mark_stage_completed("qat", summary=summary)
    evict_memory(model, optimizer)
    return summary
