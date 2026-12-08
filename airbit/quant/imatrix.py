"""Streaming activation importance matrix (imatrix) collector & per-layer loader.

Computes exact per-input-channel activation energy
    I_j = E[x_j^2] = (1 / N_tokens) * sum_t x_{t,j}^2
for every target linear projection in a Hugging Face CausalLM while streaming only
1 teacher decoder layer at a time (O(1 layer) accelerator VRAM).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from airbit.core.hardware import resolve_device, resolve_dtype
from airbit.io.logit_cache import _build_causal_mask, run_decoder_layer_forward
from airbit.io.streamer import SafetensorsLayerStreamer, evict_memory
from airbit.quant.packer import save_layer_safetensors


def _resolve_submodule(root: nn.Module, dotted: str) -> nn.Module | None:
    """Resolve a dotted attribute path on `root`, returning None if any segment is missing."""
    cur: Any = root
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur if isinstance(cur, nn.Module) else None


def _build_layer_attention_mask(
    layer: nn.Module,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    full_causal_mask: torch.Tensor,
    sliding_window: int | None,
) -> torch.Tensor:
    """Return full causal mask, or sliding-window causal mask for sliding-attention layers."""
    attn_sw = getattr(getattr(layer, "self_attn", None), "sliding_window", None)
    is_sliding = (
        getattr(layer, "attention_type", None) == "sliding_attention"
        or bool(getattr(layer, "is_sliding", False))
        or (attn_sw is not None and attn_sw > 0)
    )
    eff_window = attn_sw if (attn_sw is not None and attn_sw > 0) else sliding_window
    if not is_sliding or eff_window is None or eff_window <= 0 or seq_len <= eff_window:
        return full_causal_mask

    min_val = torch.finfo(dtype).min
    mask = torch.full((seq_len, seq_len), min_val, device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    # Mask out keys strictly outside the sliding window: (q_pos - k_pos) >= eff_window
    too_old = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=-eff_window)
    mask = mask.masked_fill(too_old, min_val)
    return mask.unsqueeze(0).unsqueeze(0)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _resolve_imatrix_output_paths(out_path: str | Path) -> tuple[Path, Path]:
    """Resolve output safetensors and metadata JSON paths.

    - If `out_path` ends with `.safetensors`: save there + sibling `.meta.json`.
    - Otherwise treat `out_path` as a directory: save `out_path/imatrix.safetensors` +
      `out_path/imatrix_meta.json`.
    """
    p = Path(out_path).resolve()
    if p.suffix == ".safetensors":
        p.parent.mkdir(parents=True, exist_ok=True)
        return p, p.with_suffix(".meta.json")
    p.mkdir(parents=True, exist_ok=True)
    return p / "imatrix.safetensors", p / "imatrix_meta.json"


@torch.no_grad()
def collect_imatrix_streaming(
    model_id: str,
    token_sequences: torch.Tensor,
    out_path: str | Path,
    batch_size: int = 4,
    device: str = "auto",
    dtype: str = "bfloat16",
    on_layer_done: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Stream teacher layers 1 at a time to collect exact per-channel E[x^2] activation importance.

    Args:
        model_id: Local checkpoint directory or Hugging Face repo ID.
        token_sequences: Token ID tensor of shape `(num_sequences, seq_len)` (or 1D `(seq_len,)`).
        out_path: Output `.safetensors` file path (writes sibling `.meta.json`) or directory path
            (writes `imatrix.safetensors` + `imatrix_meta.json`).
        batch_size: Micro-batch size of sequences pushed through each streamed layer at once.
        device: Target compute device (`"auto"`, `"cuda"`, `"mps"`, `"cpu"`).
        dtype: Compute dtype (`"bfloat16"`, `"float16"`, `"float32"`).
        on_layer_done: Optional callback `(layer_idx, num_layers, layer_metrics)` invoked per layer.

    Returns:
        Summary metadata dictionary (also written atomically to the metadata JSON file).
    """
    t0 = time.time()
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    seq_tensor = token_sequences.detach().cpu()
    if seq_tensor.ndim == 1:
        seq_tensor = seq_tensor.unsqueeze(0)
    if seq_tensor.ndim != 2 or seq_tensor.numel() == 0:
        raise ValueError(
            f"token_sequences must be a non-empty 2D tensor (num_sequences, seq_len), "
            f"got shape {tuple(token_sequences.shape)}"
        )
    seq_tensor = seq_tensor.long()
    num_seqs, seq_len = seq_tensor.shape

    safetensors_path, meta_path = _resolve_imatrix_output_paths(out_path)

    dev = resolve_device(device)
    dt = resolve_dtype(dtype, dev)
    # MPS does not support float64; accumulate on CPU there, else accumulate on `dev` in float64
    acc_device = torch.device("cpu") if dev.type == "mps" else dev

    streamer = SafetensorsLayerStreamer(model_id)
    adapter = streamer.adapter
    num_layers = adapter.num_layers
    sliding_window = getattr(adapter.text_config, "sliding_window", None)

    aux = streamer.load_aux_weights(device="cpu", dtype=dt)
    embed_w = aux[adapter.embed_weight_name]
    # Initial hidden states kept in CPU RAM: (num_seqs, seq_len, hidden_size)
    hidden_cpu = F.embedding(seq_tensor, embed_w) * adapter.embedding_scale()
    evict_memory(aux, embed_w)

    rotary_emb = adapter.build_rotary_emb()
    if rotary_emb is not None:
        rotary_emb = rotary_emb.to(device=dev)

    position_ids_1 = torch.arange(seq_len, device=dev).unsqueeze(0)
    full_causal_mask = _build_causal_mask(seq_len, dev, dt)

    imatrix_tensors: dict[str, torch.Tensor] = {}

    for layer_idx in range(num_layers):
        layer_t0 = time.time()
        layer = streamer.load_decoder_layer(layer_idx, device=dev, dtype=dt)
        layer.eval()

        layer_mask = _build_layer_attention_mask(
            layer=layer,
            seq_len=seq_len,
            device=dev,
            dtype=dt,
            full_causal_mask=full_causal_mask,
            sliding_window=sliding_window,
        )

        sum_sq: dict[str, torch.Tensor] = {}
        token_counts: dict[str, int] = {}
        handles: list[Any] = []

        def _make_pre_hook(suffix_name: str) -> Callable[[nn.Module, tuple[Any, ...]], None]:
            def _hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
                if not inputs or inputs[0] is None:
                    return
                x = inputs[0]
                x2d = x.detach().reshape(-1, x.shape[-1])
                if x2d.shape[0] == 0:
                    return
                x_f64 = x2d.to(device=acc_device, dtype=torch.float64)
                sum_sq[suffix_name].add_((x_f64 * x_f64).sum(dim=0))
                token_counts[suffix_name] += int(x2d.shape[0])

            return _hook

        for suffix in adapter.target_linear_suffixes:
            child = _resolve_submodule(layer, suffix)
            if isinstance(child, nn.Linear):
                sum_sq[suffix] = torch.zeros(child.in_features, dtype=torch.float64, device=acc_device)
                token_counts[suffix] = 0
                handles.append(child.register_forward_pre_hook(_make_pre_hook(suffix)))

        next_hidden_chunks: list[torch.Tensor] = []
        try:
            for b in range(0, num_seqs, batch_size):
                h_mb = hidden_cpu[b : b + batch_size].to(device=dev, dtype=dt)
                pos_mb = position_ids_1.expand(h_mb.shape[0], -1)
                h_out = run_decoder_layer_forward(layer, h_mb, pos_mb, layer_mask, rotary_emb)
                next_hidden_chunks.append(h_out.cpu())
        finally:
            for h in handles:
                h.remove()

        mean_vals: list[float] = []
        max_vals: list[float] = []
        for suffix, acc in sum_sq.items():
            denom = float(max(1, token_counts[suffix]))
            imp = (acc / denom).to(device="cpu", dtype=torch.float32).contiguous()
            imatrix_tensors[f"layer_{layer_idx:04d}.{suffix}"] = imp
            mean_vals.append(float(imp.mean().item()))
            max_vals.append(float(imp.max().item()))

        hidden_cpu = torch.cat(next_hidden_chunks, dim=0)
        evict_memory(layer, next_hidden_chunks, sum_sq)

        layer_metrics = {
            "num_projections": len(mean_vals),
            "mean_importance": round(sum(mean_vals) / max(1, len(mean_vals)), 6),
            "max_importance": round(max(max_vals) if max_vals else 0.0, 6),
            "elapsed_sec": round(time.time() - layer_t0, 2),
        }
        if on_layer_done is not None:
            on_layer_done(layer_idx, num_layers, layer_metrics)

    evict_memory(hidden_cpu, rotary_emb, full_causal_mask, position_ids_1)

    sf_metadata = {
        "model_id": str(model_id),
        "family": str(adapter.family_name),
        "num_layers": str(num_layers),
        "num_sequences": str(num_seqs),
        "seq_len": str(seq_len),
        "num_tokens": str(num_seqs * seq_len),
    }
    save_layer_safetensors(imatrix_tensors, safetensors_path, metadata=sf_metadata)

    summary: dict[str, Any] = {
        "model_id": str(model_id),
        "family": str(adapter.family_name),
        "num_layers": int(num_layers),
        "num_sequences": int(num_seqs),
        "seq_len": int(seq_len),
        "num_tokens": int(num_seqs * seq_len),
        "num_tensors": len(imatrix_tensors),
        "imatrix_path": str(safetensors_path),
        "meta_path": str(meta_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _atomic_write_json(meta_path, summary)
    return summary


def load_layer_imatrix(
    imatrix_path: str | Path,
    layer_idx: int,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load only the activation-importance vectors belonging to `layer_idx` via safe_open.

    Args:
        imatrix_path: Path to an `imatrix.safetensors` file or directory containing it.
        layer_idx: Zero-based transformer decoder layer index.
        device: Destination torch device for returned tensors.

    Returns:
        Mapping `{suffix: tensor}` (e.g. `{"self_attn.q_proj": Tensor(in_features,)}`).
    """
    p = Path(imatrix_path).resolve()
    sf_path = (p / "imatrix.safetensors") if p.is_dir() else p
    if not sf_path.exists():
        raise FileNotFoundError(f"Imatrix file not found: {sf_path}")

    prefix = f"layer_{layer_idx:04d}."
    target_device = torch.device(device) if isinstance(device, str) else device
    result: dict[str, torch.Tensor] = {}

    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith(prefix):
                suffix = key[len(prefix) :]
                t = f.get_tensor(key)
                if target_device.type != "cpu":
                    t = t.to(device=target_device)
                result[suffix] = t

    return result
