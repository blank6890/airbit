"""Streaming model conversion (Stage 1-2), packing (Stage 5), and Hugging Face model assembly."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

from airbit.core.checkpoint import JobState
from airbit.core.config import CompressionConfig
from airbit.core.hardware import resolve_device, resolve_dtype
from airbit.core.registry import get_model_adapter
from airbit.io.streamer import SafetensorsLayerStreamer, evict_memory
from airbit.quant.littlebit_linear import LittleBitLinear, replace_linears_in_module
from airbit.quant.packer import (
    pack_module_weights,
    save_layer_safetensors,
    summarize_packed_size_bytes,
)


def _copy_hf_metadata_files(src_dir: Path, dst_dir: Path) -> None:
    """Copy config.json and tokenizer artifacts so the output dir is a self-contained HF bundle."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    patterns = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ]
    for name in patterns:
        src = src_dir / name
        if src.exists():
            shutil.copy2(src, dst_dir / name)


def _get_nested_attr(root: nn.Module, dotted: str) -> nn.Module:
    cur: Any = root
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


def _set_nested_attr(root: nn.Module, dotted: str, value: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], value)


def _locate_model_layers(model: nn.Module) -> nn.ModuleList:
    """Return the transformer decoder ModuleList for Gemma 2, Gemma 3, Llama, Qwen, etc."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.layers
    raise AttributeError("Could not locate decoder layers on Hugging Face model.")


def stream_convert_model(
    cfg: CompressionConfig,
    on_layer_done: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stage 1-2: Stream a teacher model 1 layer at a time, initialize LittleBit-2 weights, and save."""
    t0 = time.time()
    out_dir = Path(cfg.output_dir).resolve()
    layers_dir = out_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(cfg.device)
    storage_dtype = resolve_dtype(cfg.storage_dtype, device)

    streamer = SafetensorsLayerStreamer(cfg.model_id)
    adapter = streamer.adapter
    num_layers = adapter.num_layers
    _copy_hf_metadata_files(streamer.model_dir, out_dir)

    job = JobState.load_or_create(out_dir, model_id=cfg.model_id, config=cfg.to_dict())

    start_layer, end_layer = (0, num_layers)
    if cfg.layer_range is not None:
        start_layer = max(0, cfg.layer_range[0])
        end_layer = min(num_layers, cfg.layer_range[1])

    # Load or initialize manifest
    manifest_path = out_dir / "airbit_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "format_version": "0.1.0",
            "mode": "qat",
            "model_id": cfg.model_id,
            "family": adapter.family_name,
            "base_prefix": adapter.base_prefix,
            "num_layers": num_layers,
            "target_bpw": cfg.target_bpw,
            "use_itq": cfg.use_itq,
            "storage_dtype": cfg.storage_dtype,
            "layer_ranks": {},
            "layer_metrics": {},
        }

    # Save auxiliary weights once (embed_tokens, final norm, optional lm_head)
    aux_path = out_dir / "aux_weights.safetensors"
    if not aux_path.exists():
        aux_weights = streamer.load_aux_weights(device="cpu", dtype=storage_dtype)
        save_layer_safetensors(aux_weights, aux_path)
        evict_memory(aux_weights)

    for layer_idx in range(start_layer, end_layer):
        item_id = f"layer_{layer_idx:04d}"
        layer_file = layers_dir / f"{item_id}.safetensors"
        if job.is_item_done("convert", item_id) and layer_file.exists():
            if on_layer_done:
                on_layer_done(layer_idx, end_layer, manifest["layer_metrics"].get(str(layer_idx), {}))
            continue

        # Optional sensitivity boost on first & last layers
        layer_bpw = cfg.target_bpw
        if cfg.sensitive_layer_bpw_boost > 0 and (layer_idx == 0 or layer_idx == num_layers - 1):
            layer_bpw += cfg.sensitive_layer_bpw_boost

        layer_t0 = time.time()
        layer = streamer.load_decoder_layer(layer_idx, device=device, dtype=torch.float32)

        stats = replace_linears_in_module(
            layer,
            target_suffixes=adapter.target_linear_suffixes,
            target_bpw=layer_bpw,
            use_itq=cfg.use_itq,
            itq_iters=cfg.itq_iters,
            svid_iters=cfg.svid_iters,
            align_rank_to=cfg.align_rank_to,
            min_rank=cfg.min_rank,
            storage_dtype=storage_dtype,
            seed=cfg.seed + layer_idx,
        )

        # Ensure non-linear layer weights (RMSNorm, etc.) match storage_dtype
        layer = layer.to(dtype=storage_dtype)
        save_layer_safetensors(layer.state_dict(), layer_file)

        ranks = {k: int(v.rank) for k, v in stats.items()}
        mean_err_before = sum(v.rel_error_before_itq for v in stats.values()) / max(1, len(stats))
        mean_err_after = sum(v.rel_error_after_itq for v in stats.values()) / max(1, len(stats))
        mean_energy = sum(v.spectral_energy_ratio for v in stats.values()) / max(1, len(stats))

        layer_summary = {
            "mean_rel_err_before_itq": round(mean_err_before, 5),
            "mean_rel_err_after_itq": round(mean_err_after, 5),
            "mean_spectral_energy": round(mean_energy, 5),
            "elapsed_sec": round(time.time() - layer_t0, 2),
        }
        manifest["layer_ranks"][str(layer_idx)] = ranks
        manifest["layer_metrics"][str(layer_idx)] = layer_summary
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        job.mark_item_done("convert", item_id, metrics=layer_summary)
        evict_memory(layer)

        if on_layer_done:
            on_layer_done(layer_idx, end_layer, layer_summary)

    total_elapsed = round(time.time() - t0, 2)
    summary = {
        "layers_converted": end_layer - start_layer,
        "elapsed_sec": total_elapsed,
        "output_dir": str(out_dir),
    }
    job.mark_stage_completed("convert", summary=summary)
    return summary


def pack_airbit_checkpoint(student_dir: str | Path, packed_dir: str | Path) -> dict[str, Any]:
    """Stage 5: Stream through a QAT AirBit checkpoint and pack all LittleBitLinear layers into uint8 bitstreams."""
    src = Path(student_dir).resolve()
    dst = Path(packed_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "layers").mkdir(parents=True, exist_ok=True)

    manifest = json.loads((src / "airbit_manifest.json").read_text(encoding="utf-8"))
    hf_config = AutoConfig.from_pretrained(str(src))
    adapter = get_model_adapter(hf_config)
    _copy_hf_metadata_files(src, dst)

    # Copy aux weights directly
    aux_src = src / "aux_weights.safetensors"
    if aux_src.exists():
        shutil.copy2(aux_src, dst / "aux_weights.safetensors")

    total_binary_bytes = 0
    total_other_bytes = 0
    packed_layers = 0

    for layer_idx_str, ranks in manifest["layer_ranks"].items():
        layer_idx = int(layer_idx_str)
        src_layer_file = src / "layers" / f"layer_{layer_idx:04d}.safetensors"
        if not src_layer_file.exists():
            continue

        layer = adapter.build_decoder_layer(layer_idx)
        # Swap target linears with LittleBitLinear skeletons matching exact ranks
        for suffix, rank in ranks.items():
            orig = _get_nested_attr(layer, suffix)
            assert isinstance(orig, nn.Linear)
            lb = LittleBitLinear(
                in_features=orig.in_features,
                out_features=orig.out_features,
                rank=int(rank),
                bias=orig.bias is not None,
                dtype=torch.bfloat16,
            )
            _set_nested_attr(layer, suffix, lb)

        sd = load_file(str(src_layer_file), device="cpu")
        layer.load_state_dict(sd, strict=False)
        pack_module_weights(layer)

        packed_sd = layer.state_dict()
        sizes = summarize_packed_size_bytes(packed_sd)
        total_binary_bytes += sizes["binary_bytes"]
        total_other_bytes += sizes["other_bytes"]
        packed_layers += 1

        save_layer_safetensors(packed_sd, dst / "layers" / f"layer_{layer_idx:04d}.safetensors")
        evict_memory(layer, sd, packed_sd)

    aux_bytes = (dst / "aux_weights.safetensors").stat().st_size if (dst / "aux_weights.safetensors").exists() else 0
    manifest["mode"] = "packed"
    manifest["packed_stats"] = {
        "packed_layers": packed_layers,
        "binary_mb": round(total_binary_bytes / (1024**2), 3),
        "scales_and_norms_mb": round(total_other_bytes / (1024**2), 3),
        "aux_embed_head_mb": round(aux_bytes / (1024**2), 3),
        "total_mb": round((total_binary_bytes + total_other_bytes + aux_bytes) / (1024**2), 3),
    }
    (dst / "airbit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest["packed_stats"]


def load_airbit_causal_lm(
    checkpoint_dir: str | Path,
    device: str | torch.device = "auto",
    dtype: str | torch.dtype = "bfloat16",
    packed: bool | None = None,
    runtime_backend: str | None = None,
) -> nn.Module:
    """Assemble a full Hugging Face CausalLM patched with LittleBitLinear layers (QAT or packed mode)."""
    ckpt = Path(checkpoint_dir).resolve()
    manifest = json.loads((ckpt / "airbit_manifest.json").read_text(encoding="utf-8"))
    use_packed = (manifest.get("mode") == "packed") if packed is None else packed

    dev = resolve_device(device) if isinstance(device, str) else device
    dt = resolve_dtype(dtype, dev) if isinstance(dtype, str) else dtype

    hf_config = AutoConfig.from_pretrained(str(ckpt))
    # Build zero-memory meta skeleton so 7B-70B models never allocate dense FP32 weights in RAM
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(hf_config)
    layers = _locate_model_layers(model)

    load_dev_str = str(dev) if dev.type in ("cpu", "cuda") else "cpu"

    # Patch every converted layer with LittleBitLinear skeletons and stream weights directly to `dev`
    for layer_idx_str, ranks in manifest["layer_ranks"].items():
        layer_idx = int(layer_idx_str)
        layer_mod = layers[layer_idx]
        for suffix, rank in ranks.items():
            orig = _get_nested_attr(layer_mod, suffix)
            assert isinstance(orig, nn.Linear)
            lb = LittleBitLinear(
                in_features=orig.in_features,
                out_features=orig.out_features,
                rank=int(rank),
                bias=orig.bias is not None,
                dtype=dt,
                runtime_backend=runtime_backend,
            )
            if use_packed:
                lb.pack()
            _set_nested_attr(layer_mod, suffix, lb)

        # Materialize any remaining meta params (e.g. RMSNorm weights) in this layer on `dev`
        layer_mod.to_empty(device=dev)

        layer_file = ckpt / "layers" / f"layer_{layer_idx:04d}.safetensors"
        if layer_file.exists():
            layer_sd = load_file(str(layer_file), device=load_dev_str)
            # If loading QAT file into packed mode or vice-versa, handle transparently
            if use_packed and any(k.endswith(".u_latent") for k in layer_sd):
                for suffix in ranks:
                    _get_nested_attr(layer_mod, suffix).unpack_to_qat(dtype=dt)
                layer_mod.load_state_dict(layer_sd, strict=False, assign=True)
                pack_module_weights(layer_mod)
            else:
                layer_mod.load_state_dict(layer_sd, strict=False, assign=True)
            del layer_sd

    # Materialize remaining meta modules (embed_tokens, norm, lm_head) directly on `dev`
    for name, mod in model.named_modules():
        if any(p.is_meta for p in mod.parameters(recurse=False)) or any(
            b is not None and b.is_meta for b in mod.buffers(recurse=False)
        ):
            mod.to_empty(device=dev, recurse=False)

    # Re-initialize model-level RoPE buffers (non-persistent inv_freq is uninitialized after meta->to_empty)
    backbone = getattr(model, "language_model", model)
    backbone_model = getattr(backbone, "model", backbone)
    if hasattr(backbone_model, "rotary_emb") and backbone_model.rotary_emb is not None:
        rot_cls = type(backbone_model.rotary_emb)
        text_cfg = getattr(hf_config, "text_config", hf_config)
        backbone_model.rotary_emb = rot_cls(config=text_cfg).to(device=dev)

    # Load auxiliary weights (embed_tokens, norm, optional lm_head)
    aux_file = ckpt / "aux_weights.safetensors"
    if aux_file.exists():
        aux_sd = load_file(str(aux_file), device=load_dev_str)
        model.load_state_dict(aux_sd, strict=False, assign=True)
        del aux_sd
        if getattr(hf_config, "tie_word_embeddings", True) and hasattr(model, "tie_weights"):
            model.tie_weights()

    # Cast floating tensors while preserving uint8 packed bitstreams (and keeping RoPE inv_freq in fp32)
    for param in model.parameters():
        if param.is_floating_point():
            param.data = param.data.to(device=dev, dtype=dt)
    for buf_name, buf in model.named_buffers():
        if buf is None:
            continue
        parent_name, _, leaf = buf_name.rpartition(".")
        parent = _get_nested_attr(model, parent_name) if parent_name else model
        if "inv_freq" in leaf:
            parent._buffers[leaf] = buf.to(device=dev)
        elif buf.is_floating_point():
            parent._buffers[leaf] = buf.to(device=dev, dtype=dt)
        else:
            parent._buffers[leaf] = buf.to(device=dev)

    return model
