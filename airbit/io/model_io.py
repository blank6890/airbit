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
from airbit.core.config import CompressionConfig, resolve_projection_spec
from airbit.core.hardware import resolve_device, resolve_dtype
from airbit.core.registry import get_model_adapter
from airbit.io.streamer import SafetensorsLayerStreamer, evict_memory
from airbit.quant.aux_quant import (
    QuantizedEmbedding,
    QuantizedLMHead,
    quantize_aux_state_dict,
)
from airbit.quant.group_quant import GroupQuantLinear
from airbit.quant.imatrix import load_layer_imatrix
from airbit.quant.littlebit_linear import LittleBitLinear
from airbit.quant.packer import (
    pack_module_weights,
    save_layer_safetensors,
    summarize_packed_size_bytes,
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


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


def _try_get_nested_attr(root: nn.Module, dotted: str) -> nn.Module | None:
    cur: Any = root
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur if isinstance(cur, nn.Module) else None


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


def get_manifest_layer_specs(manifest: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Return per-layer projection specs, falling back to legacy `layer_ranks` manifests."""
    layer_specs = manifest.get("layer_specs")
    if layer_specs:
        return layer_specs
    return {
        layer_idx_str: {
            suffix: {"type": "littlebit", "rank": int(rank)}
            for suffix, rank in ranks.items()
        }
        for layer_idx_str, ranks in manifest.get("layer_ranks", {}).items()
    }


def build_quant_linear_from_spec(
    spec: dict[str, Any],
    orig_linear: nn.Linear,
    dtype: torch.dtype,
    runtime_backend: str | None = None,
    packed: bool = False,
) -> LittleBitLinear | GroupQuantLinear:
    """Construct a `LittleBitLinear` or `GroupQuantLinear` skeleton from a projection spec dict."""
    spec_type = spec.get("type", "littlebit")
    lora_rank = int(spec.get("lora_rank", 0))
    lora_alpha = spec.get("lora_alpha")
    has_bias = orig_linear.bias is not None

    if spec_type == "littlebit":
        mod: LittleBitLinear | GroupQuantLinear = LittleBitLinear(
            in_features=orig_linear.in_features,
            out_features=orig_linear.out_features,
            rank=int(spec["rank"]),
            bias=has_bias,
            dtype=dtype,
            runtime_backend=runtime_backend,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
    elif spec_type == "group_quant":
        mod = GroupQuantLinear(
            in_features=orig_linear.in_features,
            out_features=orig_linear.out_features,
            bits=int(spec["bits"]),
            group_size=int(spec["group_size"]),
            bias=has_bias,
            dtype=dtype,
            runtime_backend=runtime_backend,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
    else:
        raise ValueError(f"Unsupported projection spec type: {spec_type!r}")

    if packed:
        mod.pack()
    return mod


def stream_convert_model(
    cfg: CompressionConfig,
    on_layer_done: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stage 1-2: Stream a teacher model 1 layer at a time, initialize LittleBit-2 / hybrid weights, and save."""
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
        manifest.setdefault("layer_specs", {})
        manifest.setdefault("layer_ranks", {})
        manifest.setdefault("layer_metrics", {})
    else:
        manifest = {
            "format_version": "0.2.0",
            "mode": "qat",
            "model_id": cfg.model_id,
            "family": adapter.family_name,
            "base_prefix": adapter.base_prefix,
            "num_layers": num_layers,
            "target_bpw": cfg.target_bpw,
            "quant_preset": cfg.quant_preset,
            "imatrix_path": cfg.imatrix_path,
            "group_size": cfg.group_size,
            "lora_rank": cfg.lora_rank,
            "use_itq": cfg.use_itq,
            "storage_dtype": cfg.storage_dtype,
            "layer_specs": {},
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

        layer_t0 = time.time()
        layer = streamer.load_decoder_layer(layer_idx, device=device, dtype=torch.float32)
        layer_imatrix = (
            load_layer_imatrix(cfg.imatrix_path, layer_idx, device=device)
            if cfg.imatrix_path is not None
            else None
        )

        layer_specs: dict[str, dict[str, Any]] = {}
        littlebit_ranks: dict[str, int] = {}
        errs_before: list[float] = []
        errs_after: list[float] = []
        weighted_errs: list[float] = []
        spectral_energies: list[float] = []

        for suffix in adapter.target_linear_suffixes:
            child = _try_get_nested_attr(layer, suffix)
            if not isinstance(child, nn.Linear):
                continue

            spec = resolve_projection_spec(
                preset=cfg.quant_preset,
                layer_idx=layer_idx,
                num_layers=num_layers,
                suffix=suffix,
                cfg=cfg,
                out_features=child.out_features,
                in_features=child.in_features,
            )
            act_imp = layer_imatrix.get(suffix) if layer_imatrix is not None else None
            proj_lora_rank = int(spec.get("lora_rank", 0))

            if spec["type"] == "littlebit":
                qmod, lb_res = LittleBitLinear.from_linear(
                    child,
                    target_bpw=float(spec["target_bpw"]),
                    rank=int(spec["rank"]),
                    use_itq=cfg.use_itq,
                    itq_iters=cfg.itq_iters,
                    svid_iters=cfg.svid_iters,
                    align_rank_to=cfg.align_rank_to,
                    min_rank=cfg.min_rank,
                    storage_dtype=storage_dtype,
                    seed=cfg.seed + layer_idx,
                    act_importance=act_imp,
                    lora_rank=proj_lora_rank,
                )
                spec["rank"] = int(lb_res.rank)
                littlebit_ranks[suffix] = int(lb_res.rank)
                errs_before.append(lb_res.rel_error_before_itq)
                errs_after.append(lb_res.rel_error_after_itq)
                spectral_energies.append(lb_res.spectral_energy_ratio)
            elif spec["type"] == "group_quant":
                qmod, gq_res = GroupQuantLinear.from_linear(
                    child,
                    bits=int(spec["bits"]),
                    group_size=int(spec["group_size"]),
                    act_importance=act_imp,
                    storage_dtype=storage_dtype,
                    lora_rank=proj_lora_rank,
                )
                errs_before.append(gq_res.rel_error)
                errs_after.append(gq_res.rel_error)
                weighted_errs.append(gq_res.weighted_rel_error)
            else:
                raise ValueError(f"Unsupported projection spec type: {spec['type']!r}")

            _set_nested_attr(layer, suffix, qmod)
            layer_specs[suffix] = spec

        # Ensure non-linear layer weights (RMSNorm, etc.) match storage_dtype
        layer = layer.to(dtype=storage_dtype)
        save_layer_safetensors(layer.state_dict(), layer_file)

        mean_err_before = sum(errs_before) / max(1, len(errs_before))
        mean_err_after = sum(errs_after) / max(1, len(errs_after))
        layer_summary: dict[str, Any] = {
            "mean_rel_err_before_itq": round(mean_err_before, 5),
            "mean_rel_err_after_itq": round(mean_err_after, 5),
            "elapsed_sec": round(time.time() - layer_t0, 2),
        }
        if spectral_energies:
            layer_summary["mean_spectral_energy"] = round(
                sum(spectral_energies) / len(spectral_energies), 5
            )
        if weighted_errs:
            layer_summary["mean_weighted_rel_err"] = round(
                sum(weighted_errs) / len(weighted_errs), 5
            )

        manifest["layer_specs"][str(layer_idx)] = layer_specs
        # Keep layer_ranks populated for pure LittleBit layers for backward compatibility
        if layer_specs and all(s.get("type") == "littlebit" for s in layer_specs.values()):
            manifest["layer_ranks"][str(layer_idx)] = littlebit_ranks
        manifest["layer_metrics"][str(layer_idx)] = layer_summary
        _atomic_write_json(manifest_path, manifest)

        job.mark_item_done("convert", item_id, metrics=layer_summary)
        evict_memory(layer, layer_imatrix)

        if on_layer_done:
            on_layer_done(layer_idx, end_layer, layer_summary)

    total_elapsed = round(time.time() - t0, 2)
    summary = {
        "layers_converted": end_layer - start_layer,
        "quant_preset": cfg.quant_preset,
        "elapsed_sec": total_elapsed,
        "output_dir": str(out_dir),
    }
    job.mark_stage_completed("convert", summary=summary)
    return summary


def pack_airbit_checkpoint(
    student_dir: str | Path,
    packed_dir: str | Path,
    embed_bits: int = 16,
    embed_group_size: int = 64,
) -> dict[str, Any]:
    """Stage 5: Stream through a QAT AirBit checkpoint and pack all quantized layers & optional aux weights."""
    if embed_bits not in (4, 8, 16):
        raise ValueError(f"embed_bits must be one of (4, 8, 16), got {embed_bits}")

    src = Path(student_dir).resolve()
    dst = Path(packed_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "layers").mkdir(parents=True, exist_ok=True)

    manifest = json.loads((src / "airbit_manifest.json").read_text(encoding="utf-8"))
    hf_config = AutoConfig.from_pretrained(str(src))
    adapter = get_model_adapter(hf_config)
    _copy_hf_metadata_files(src, dst)

    # Handle auxiliary weights (embed_tokens, final norm, optional lm_head)
    aux_src = src / "aux_weights.safetensors"
    aux_dst = dst / "aux_weights.safetensors"
    if aux_src.exists():
        if embed_bits in (4, 8):
            aux_sd = load_file(str(aux_src), device="cpu")
            aux_adapter = get_model_adapter(hf_config, tensor_names=set(aux_sd.keys()))
            embed_key = aux_adapter.embed_weight_name
            if embed_key not in aux_sd:
                fallback_key = f"{manifest.get('base_prefix', 'model.')}embed_tokens.weight"
                if fallback_key in aux_sd:
                    embed_key = fallback_key

            if embed_key not in aux_sd and manifest.get("aux_quant"):
                # Already quantized auxiliary weights
                shutil.copy2(aux_src, aux_dst)
                evict_memory(aux_sd)
            else:
                lm_head_key = aux_adapter.lm_head_weight_name
                if (
                    aux_adapter.tie_word_embeddings
                    and lm_head_key in aux_sd
                    and torch.equal(aux_sd[embed_key], aux_sd[lm_head_key])
                ):
                    aux_sd[lm_head_key] = aux_sd[embed_key]

                quant_aux_sd, aux_quant_meta = quantize_aux_state_dict(
                    aux_sd,
                    embed_key=embed_key,
                    lm_head_key=lm_head_key,
                    bits=embed_bits,
                    group_size=embed_group_size,
                )
                save_layer_safetensors(quant_aux_sd, aux_dst)
                manifest["aux_quant"] = aux_quant_meta
                evict_memory(aux_sd, quant_aux_sd)
        else:
            shutil.copy2(aux_src, aux_dst)

    pack_dtype = torch.float16 if manifest.get("storage_dtype") == "float16" else torch.bfloat16
    layer_specs_map = get_manifest_layer_specs(manifest)

    total_binary_bytes = 0
    total_other_bytes = 0
    packed_layers = 0

    for layer_idx_str, specs in layer_specs_map.items():
        layer_idx = int(layer_idx_str)
        src_layer_file = src / "layers" / f"layer_{layer_idx:04d}.safetensors"
        if not src_layer_file.exists():
            continue

        sd = load_file(str(src_layer_file), device="cpu")
        layer = adapter.build_decoder_layer(layer_idx)
        for suffix, spec in specs.items():
            orig = _get_nested_attr(layer, suffix)
            assert isinstance(orig, nn.Linear)
            eff_spec = spec
            if f"{suffix}.lora_a" in sd and int(spec.get("lora_rank", 0)) <= 0:
                eff_spec = {**spec, "lora_rank": int(sd[f"{suffix}.lora_a"].shape[0])}
            already_packed = (f"{suffix}.u_packed" in sd) or (f"{suffix}.qweight" in sd)
            qmod = build_quant_linear_from_spec(
                eff_spec,
                orig,
                dtype=pack_dtype,
                packed=already_packed,
            )
            _set_nested_attr(layer, suffix, qmod)

        layer.load_state_dict(sd, strict=False)
        pack_module_weights(layer)

        packed_sd = layer.state_dict()
        sizes = summarize_packed_size_bytes(packed_sd)
        total_binary_bytes += sizes["binary_bytes"]
        total_other_bytes += sizes["other_bytes"]
        packed_layers += 1

        save_layer_safetensors(packed_sd, dst / "layers" / f"layer_{layer_idx:04d}.safetensors")
        evict_memory(layer, sd, packed_sd)

    aux_bytes = aux_dst.stat().st_size if aux_dst.exists() else 0
    manifest["mode"] = "packed"
    manifest["packed_stats"] = {
        "packed_layers": packed_layers,
        "embed_bits": int(embed_bits),
        "binary_mb": round(total_binary_bytes / (1024**2), 3),
        "scales_and_norms_mb": round(total_other_bytes / (1024**2), 3),
        "aux_embed_head_mb": round(aux_bytes / (1024**2), 3),
        "total_mb": round((total_binary_bytes + total_other_bytes + aux_bytes) / (1024**2), 3),
    }
    _atomic_write_json(dst / "airbit_manifest.json", manifest)
    return manifest["packed_stats"]


def _extract_embed_scale(orig_embed: nn.Module, fallback_scale: float) -> float | None:
    """Detect whether an HF embedding module scales outputs internally (e.g. Gemma *ScaledWordEmbedding)."""
    if hasattr(orig_embed, "scalar_embed_scale"):
        return float(orig_embed.scalar_embed_scale)
    if hasattr(orig_embed, "embed_scale"):
        raw = orig_embed.embed_scale
        if isinstance(raw, torch.Tensor):
            return float(fallback_scale) if raw.is_meta else float(raw.item())
        if raw is not None:
            return float(raw)
    return None


def load_airbit_causal_lm(
    checkpoint_dir: str | Path,
    device: str | torch.device = "auto",
    dtype: str | torch.dtype = "bfloat16",
    packed: bool | None = None,
    runtime_backend: str | None = None,
) -> nn.Module:
    """Assemble a full Hugging Face CausalLM patched with AirBit quantized layers (QAT or packed mode)."""
    ckpt = Path(checkpoint_dir).resolve()
    manifest = json.loads((ckpt / "airbit_manifest.json").read_text(encoding="utf-8"))
    use_packed = (manifest.get("mode") == "packed") if packed is None else packed

    dev = resolve_device(device) if isinstance(device, str) else device
    dt = resolve_dtype(dtype, dev) if isinstance(dtype, str) else dtype

    hf_config = AutoConfig.from_pretrained(str(ckpt))
    adapter = get_model_adapter(hf_config)

    # Build zero-memory meta skeleton so 7B-70B models never allocate dense FP32 weights in RAM
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(hf_config)
    layers = _locate_model_layers(model)

    load_dev_str = str(dev) if dev.type in ("cpu", "cuda") else "cpu"
    layer_specs_map = get_manifest_layer_specs(manifest)

    # Patch every converted layer with LittleBitLinear / GroupQuantLinear and stream weights directly to `dev`
    for layer_idx_str, specs in layer_specs_map.items():
        layer_idx = int(layer_idx_str)
        layer_mod = layers[layer_idx]
        layer_file = ckpt / "layers" / f"layer_{layer_idx:04d}.safetensors"
        layer_sd = load_file(str(layer_file), device=load_dev_str) if layer_file.exists() else None

        for suffix, spec in specs.items():
            orig = _get_nested_attr(layer_mod, suffix)
            assert isinstance(orig, nn.Linear)
            eff_spec = spec
            if layer_sd is not None and f"{suffix}.lora_a" in layer_sd and int(spec.get("lora_rank", 0)) <= 0:
                eff_spec = {**spec, "lora_rank": int(layer_sd[f"{suffix}.lora_a"].shape[0])}

            if layer_sd is not None:
                suffix_is_packed = (f"{suffix}.u_packed" in layer_sd) or (f"{suffix}.qweight" in layer_sd)
            else:
                suffix_is_packed = use_packed

            qmod = build_quant_linear_from_spec(
                eff_spec,
                orig,
                dtype=dt,
                runtime_backend=runtime_backend,
                packed=suffix_is_packed,
            )
            _set_nested_attr(layer_mod, suffix, qmod)

        # Materialize any remaining meta params (e.g. RMSNorm weights) in this layer on `dev`
        layer_mod.to_empty(device=dev)

        if layer_sd is not None:
            layer_mod.load_state_dict(layer_sd, strict=False, assign=True)
            del layer_sd
            if use_packed:
                pack_module_weights(layer_mod)
            else:
                for sub in layer_mod.modules():
                    if isinstance(sub, (LittleBitLinear, GroupQuantLinear)) and sub.is_packed:
                        sub.unpack_to_qat(dtype=dt)

    # Swap embed_tokens / lm_head with QuantizedEmbedding / QuantizedLMHead before materializing meta tensors
    aux_quant = manifest.get("aux_quant")
    q_embed: QuantizedEmbedding | None = None
    q_lm_head: QuantizedLMHead | None = None
    backbone = getattr(model, "language_model", model)
    backbone_model = getattr(backbone, "model", backbone)

    if aux_quant:
        q_bits = int(aux_quant["bits"])
        q_group_size = int(aux_quant.get("group_size", 64))
        embed_prefix = aux_quant.get("embed_prefix") or f"{manifest.get('base_prefix', 'model.')}embed_tokens"
        lm_head_prefix = aux_quant.get("lm_head_prefix") or adapter.lm_head_weight_name.removesuffix(".weight")

        orig_embed = _try_get_nested_attr(model, embed_prefix)
        if orig_embed is not None:
            embed_scale = _extract_embed_scale(orig_embed, fallback_scale=adapter.embedding_scale())
            with torch.device("meta"):
                q_embed = QuantizedEmbedding(
                    num_embeddings=int(orig_embed.num_embeddings),
                    embedding_dim=int(orig_embed.embedding_dim),
                    bits=q_bits,
                    group_size=q_group_size,
                    padding_idx=getattr(orig_embed, "padding_idx", None),
                    compute_dtype=dt,
                    embed_scale=embed_scale,
                )
            _set_nested_attr(model, embed_prefix, q_embed)

        orig_lm_head = _try_get_nested_attr(model, lm_head_prefix)
        if orig_lm_head is not None:
            with torch.device("meta"):
                q_lm_head = QuantizedLMHead(
                    in_features=int(orig_lm_head.in_features),
                    out_features=int(orig_lm_head.out_features),
                    bits=q_bits,
                    group_size=q_group_size,
                    bias=(getattr(orig_lm_head, "bias", None) is not None),
                    compute_dtype=dt,
                )
            _set_nested_attr(model, lm_head_prefix, q_lm_head)

    # Materialize remaining meta modules (embed_tokens, norm, lm_head) directly on `dev`
    for _name, mod in model.named_modules():
        if any(p.is_meta for p in mod.parameters(recurse=False)) or any(
            b is not None and b.is_meta for b in mod.buffers(recurse=False)
        ):
            mod.to_empty(device=dev, recurse=False)

    # Restore non-persistent Gemma scaled-embedding buffer if unquantized
    if q_embed is None and hasattr(backbone_model, "embed_tokens"):
        emb = backbone_model.embed_tokens
        if hasattr(emb, "scalar_embed_scale") and hasattr(emb, "embed_scale"):
            if isinstance(emb.embed_scale, torch.Tensor):
                emb.embed_scale.fill_(float(emb.scalar_embed_scale))

    # Re-initialize model-level RoPE buffers (non-persistent inv_freq is uninitialized after meta->to_empty)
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
        if aux_quant:
            if q_embed is not None:
                for bkey, bval in list(q_embed._buffers.items()):
                    if bval is not None:
                        q_embed._buffers[bkey] = bval.to(device=dev)
                q_embed.compute_dtype = dt
            if q_lm_head is not None:
                if aux_quant.get("tied", False) and q_embed is not None:
                    q_lm_head.tie_to_embedding(q_embed)
                else:
                    for bkey, bval in list(q_lm_head._buffers.items()):
                        if bval is not None:
                            q_lm_head._buffers[bkey] = bval.to(device=dev)
                q_lm_head.compute_dtype = dt
        elif getattr(hf_config, "tie_word_embeddings", True) and hasattr(model, "tie_weights"):
            model.tie_weights()

    # Cast floating tensors while preserving packed bitstreams, quantized aux FP16 scales/zeros, and RoPE inv_freq
    quant_aux_mods = tuple(m for m in (q_embed, q_lm_head) if m is not None)
    for param in model.parameters():
        if param.is_floating_point():
            param.data = param.data.to(device=dev, dtype=dt)
    for buf_name, buf in model.named_buffers():
        if buf is None:
            continue
        parent_name, _, leaf = buf_name.rpartition(".")
        parent = _get_nested_attr(model, parent_name) if parent_name else model
        if parent in quant_aux_mods:
            # Already positioned on `dev` with native uint8/int8/fp16 storage & tied identity preserved
            continue
        if "inv_freq" in leaf or leaf == "embed_scale":
            parent._buffers[leaf] = buf.to(device=dev)
        elif buf.is_floating_point():
            parent._buffers[leaf] = buf.to(device=dev, dtype=dt)
        else:
            parent._buffers[leaf] = buf.to(device=dev)

    return model
