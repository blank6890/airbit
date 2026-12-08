"""Stage 3a: Streaming 1-block-at-a-time local MSE + cosine activation distillation."""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from airbit.core.checkpoint import JobState
from airbit.core.config import DistillConfig
from airbit.core.hardware import resolve_device, resolve_dtype
from airbit.io.logit_cache import _build_causal_mask, run_decoder_layer_forward
from airbit.io.model_io import (
    _atomic_write_json,
    _copy_hf_metadata_files,
    _get_nested_attr,
    _set_nested_attr,
    build_quant_linear_from_spec,
    get_manifest_layer_specs,
)
from airbit.io.streamer import SafetensorsLayerStreamer, evict_memory
from airbit.quant.group_quant import clamp_group_quant_scales_
from airbit.quant.packer import save_layer_safetensors


def _build_student_block(
    adapter: Any,
    layer_idx: int,
    specs: dict[str, dict[str, Any] | int],
    layer_file: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> nn.Module:
    layer = adapter.build_decoder_layer(layer_idx)
    sd = load_file(str(layer_file), device="cpu")
    for suffix, raw_spec in specs.items():
        orig = _get_nested_attr(layer, suffix)
        assert isinstance(orig, nn.Linear)
        spec: dict[str, Any] = (
            {"type": "littlebit", "rank": int(raw_spec)}
            if isinstance(raw_spec, int)
            else dict(raw_spec)
        )
        if f"{suffix}.lora_a" in sd and int(spec.get("lora_rank", 0)) <= 0:
            spec["lora_rank"] = int(sd[f"{suffix}.lora_a"].shape[0])
        qmod = build_quant_linear_from_spec(spec, orig, dtype=dtype, packed=False)
        _set_nested_attr(layer, suffix, qmod)

    layer.load_state_dict(sd, strict=False)
    return layer.to(device=device, dtype=dtype)


def _activation_distill_loss(
    student_out: torch.Tensor,
    teacher_out: torch.Tensor,
    cosine_weight: float = 0.1,
    block_input: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scale-invariant normalized MSE + optional cosine distance loss.

    With ``block_input`` (the student block's input hidden states) both terms are measured on what
    the block *adds* to the residual stream: the student's update ``student_out - block_input`` vs
    the update it needs, ``teacher_out - block_input``. Without it, they are measured on full block
    outputs, where the residual stream dominates: the cosine term then sits near 1 and gives almost
    no gradient, and the loss scale shrinks as the residual grows with depth.
    """
    s = student_out.float()
    t = teacher_out.float()
    if block_input is not None:
        x = block_input.float()
        s, t = s - x, t - x  # MSE numerator is unchanged; normalizer and cosine see the block update
    denom = t.pow(2).mean().clamp_min(1e-6)
    rel_mse = F.mse_loss(s, t) / denom
    if cosine_weight > 0.0:
        cos_loss = 1.0 - F.cosine_similarity(s.reshape(-1, s.shape[-1]), t.reshape(-1, t.shape[-1]), dim=-1).mean()
        return rel_mse + cosine_weight * cos_loss
    return rel_mse


def run_blockwise_distillation(
    cfg: DistillConfig,
    token_sequences: torch.Tensor,
    on_layer_done: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stage 3a: Distill each LittleBit block sequentially against streamed FP16 teacher blocks.

    Never holds both the teacher block and the student block in accelerator memory at once:
      1. Stream teacher block i -> compute teacher outputs on CPU buffer -> evict teacher block i.
      2. Load student block i -> optimize LittleBit params against teacher outputs -> propagate
         student activations to layer i+1 -> save student block i -> evict student block i.
    """
    t0 = time.time()
    torch.manual_seed(cfg.seed)

    student_src = Path(cfg.student_dir).resolve()
    out_dir = Path(cfg.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "layers").mkdir(parents=True, exist_ok=True)

    dev = resolve_device(cfg.device)
    dt = resolve_dtype(cfg.dtype, dev)

    manifest = json.loads((student_src / "airbit_manifest.json").read_text(encoding="utf-8"))
    _copy_hf_metadata_files(student_src, out_dir)
    if (student_src / "aux_weights.safetensors").exists():
        shutil.copy2(student_src / "aux_weights.safetensors", out_dir / "aux_weights.safetensors")

    streamer = SafetensorsLayerStreamer(cfg.teacher_model_id)
    adapter = streamer.adapter
    job = JobState.load_or_create(out_dir, model_id=cfg.teacher_model_id, config=cfg.to_dict())

    aux = streamer.load_aux_weights(device="cpu", dtype=dt)
    embed_w = aux[adapter.embed_weight_name]
    rotary_emb = adapter.build_rotary_emb()
    if rotary_emb is not None:
        rotary_emb = rotary_emb.to(device=dev)

    seq_batch = token_sequences[: cfg.num_samples, : cfg.seq_len].long()
    num_samples, seq_len = seq_batch.shape
    position_ids_1 = torch.arange(seq_len, device=dev).unsqueeze(0)
    causal_mask = _build_causal_mask(seq_len, dev, dt)

    # Initial hidden states on CPU RAM
    teacher_in_cpu = F.embedding(seq_batch, embed_w) * adapter.embedding_scale()
    student_in_cpu = teacher_in_cpu.clone()
    evict_memory(aux, embed_w)

    layer_specs_map = get_manifest_layer_specs(manifest)
    layer_indices = sorted(int(k) for k in layer_specs_map.keys())
    all_metrics: dict[str, Any] = {}

    for layer_idx in layer_indices:
        layer_t0 = time.time()
        item_id = f"layer_{layer_idx:04d}"
        specs = layer_specs_map[str(layer_idx)]
        src_layer_file = student_src / "layers" / f"{item_id}.safetensors"
        dst_layer_file = out_dir / "layers" / f"{item_id}.safetensors"

        # Step 1: Stream teacher layer i and record target hidden states
        teacher_layer = streamer.load_decoder_layer(layer_idx, device=dev, dtype=dt)
        teacher_layer.eval()
        teacher_outs: list[torch.Tensor] = []
        with torch.no_grad():
            for b in range(0, num_samples, cfg.batch_size):
                h_t = teacher_in_cpu[b : b + cfg.batch_size].to(device=dev, dtype=dt)
                pos = position_ids_1.expand(h_t.shape[0], -1)
                out_t = run_decoder_layer_forward(teacher_layer, h_t, pos, causal_mask, rotary_emb)
                teacher_outs.append(out_t.cpu())
        teacher_targets_cpu = torch.cat(teacher_outs, dim=0)
        evict_memory(teacher_layer, teacher_outs)

        # Step 2: Load student block i (from dst if resuming, else from src)
        load_from = dst_layer_file if (job.is_item_done("blockwise_distill", item_id) and dst_layer_file.exists()) else src_layer_file
        student_layer = _build_student_block(adapter, layer_idx, specs, load_from, device=dev, dtype=dt)

        if not (job.is_item_done("blockwise_distill", item_id) and dst_layer_file.exists()):
            def _eval_block_loss() -> float:
                student_layer.eval()
                eval_losses: list[float] = []
                with torch.no_grad():
                    for b in range(0, num_samples, cfg.batch_size):
                        h_s = student_in_cpu[b : b + cfg.batch_size].to(device=dev, dtype=dt)
                        t_y = teacher_targets_cpu[b : b + cfg.batch_size].to(device=dev, dtype=dt)
                        pos = position_ids_1.expand(h_s.shape[0], -1)
                        s_y = run_decoder_layer_forward(student_layer, h_s, pos, causal_mask, rotary_emb)
                        block_in = h_s if cfg.loss_on_block_delta else None
                        eval_losses.append(
                            float(_activation_distill_loss(s_y, t_y, cfg.cosine_loss_weight, block_in).item())
                        )
                return sum(eval_losses) / max(1, len(eval_losses))

            # Evaluate initial loss and snapshot CPU checkpoint before block training
            loss_before = _eval_block_loss()
            best_state = {k: v.detach().cpu().clone() for k, v in student_layer.state_dict().items()}

            # Optimize student block parameters in float32 master precision or current dtype
            student_layer.train()
            optimizer = torch.optim.AdamW(
                student_layer.parameters(),
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
            )
            had_nonfinite = False
            for _epoch in range(cfg.epochs_per_block):
                perm = torch.randperm(num_samples)
                for b in range(0, num_samples, cfg.batch_size):
                    idx = perm[b : b + cfg.batch_size]
                    h_s = student_in_cpu[idx].to(device=dev, dtype=dt)
                    t_y = teacher_targets_cpu[idx].to(device=dev, dtype=dt)
                    pos = position_ids_1.expand(h_s.shape[0], -1)

                    optimizer.zero_grad(set_to_none=True)
                    s_y = run_decoder_layer_forward(student_layer, h_s, pos, causal_mask, rotary_emb)
                    block_in = h_s if cfg.loss_on_block_delta else None
                    loss = _activation_distill_loss(s_y, t_y, cfg.cosine_loss_weight, block_in)
                    if not torch.isfinite(loss):
                        had_nonfinite = True
                        break
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student_layer.parameters(), 1.0)
                    optimizer.step()
                    clamp_group_quant_scales_(student_layer)
                if had_nonfinite:
                    break

            loss_after = float("nan") if had_nonfinite else _eval_block_loss()
            rolled_back = False
            if (not math.isfinite(loss_after)) or (
                math.isfinite(loss_before) and loss_after >= loss_before
            ):
                student_layer.load_state_dict({k: v.to(device=dev) for k, v in best_state.items()})
                loss_after = loss_before
                rolled_back = True

            save_layer_safetensors(student_layer.state_dict(), dst_layer_file)
            evict_memory(optimizer, best_state)

            metrics = {
                "loss_before": round(loss_before, 5),
                "loss_after": round(loss_after, 5),
                "rolled_back": rolled_back,
                "elapsed_sec": round(time.time() - layer_t0, 2),
            }
            all_metrics[str(layer_idx)] = metrics
            job.mark_item_done("blockwise_distill", item_id, metrics=metrics)
        else:
            metrics = job.stages["blockwise_distill"].metrics.get(item_id, {})
            all_metrics[str(layer_idx)] = metrics

        # Step 3: Propagate student activations forward for layer i+1
        student_layer.eval()
        next_student_outs: list[torch.Tensor] = []
        with torch.no_grad():
            for b in range(0, num_samples, cfg.batch_size):
                h_s = student_in_cpu[b : b + cfg.batch_size].to(device=dev, dtype=dt)
                pos = position_ids_1.expand(h_s.shape[0], -1)
                s_y = run_decoder_layer_forward(student_layer, h_s, pos, causal_mask, rotary_emb)
                next_student_outs.append(s_y.cpu())

        teacher_in_cpu = teacher_targets_cpu
        student_in_cpu = torch.cat(next_student_outs, dim=0)
        evict_memory(student_layer, next_student_outs)

        if on_layer_done:
            on_layer_done(layer_idx, len(layer_indices), metrics)

    manifest["distill_metrics"] = all_metrics
    _atomic_write_json(out_dir / "airbit_manifest.json", manifest)

    summary = {
        "layers_distilled": len(layer_indices),
        "elapsed_sec": round(time.time() - t0, 2),
        "output_dir": str(out_dir),
    }
    job.mark_stage_completed("blockwise_distill", summary=summary)
    return summary
