"""Single-pass streaming offline top-K teacher logit extractor & zstd disk cache."""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
import zstandard as zstd

from airbit.core.hardware import resolve_device, resolve_dtype
from airbit.io.streamer import SafetensorsLayerStreamer, evict_memory


@dataclass
class TopKLogitShard:
    input_ids: torch.Tensor  # (N, S) int32
    topk_indices: torch.Tensor  # (N, S, K) int32
    topk_logprobs: torch.Tensor  # (N, S, K) float16


def save_logit_shard(shard: TopKLogitShard, path: Path, compression_level: int = 3) -> Path:
    """Serialize and zstd-compress a TopKLogitShard atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(
        {
            "input_ids": shard.input_ids.cpu().to(torch.int32),
            "topk_indices": shard.topk_indices.cpu().to(torch.int32),
            "topk_logprobs": shard.topk_logprobs.cpu().to(torch.float16),
        },
        buf,
    )
    cctx = zstd.ZstdCompressor(level=compression_level)
    compressed = cctx.compress(buf.getvalue())
    tmp = path.with_suffix(".zst.tmp")
    tmp.write_bytes(compressed)
    tmp.replace(path)
    return path


def load_logit_shard(path: Path) -> TopKLogitShard:
    """Load and decompress a TopKLogitShard from disk."""
    dctx = zstd.ZstdDecompressor()
    raw = dctx.decompress(path.read_bytes())
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    return TopKLogitShard(
        input_ids=payload["input_ids"],
        topk_indices=payload["topk_indices"],
        topk_logprobs=payload["topk_logprobs"],
    )


def iter_logit_cache_shards(cache_dir: str | Path) -> Iterator[TopKLogitShard]:
    """Yield every compressed top-K logit shard in `cache_dir`."""
    cdir = Path(cache_dir).resolve()
    index = json.loads((cdir / "cache_index.json").read_text(encoding="utf-8"))
    for rel in index["shards"]:
        yield load_logit_shard(cdir / rel)


def _build_causal_mask(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Create a standard 4D additive causal attention mask (1, 1, S, S)."""
    mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    return mask.unsqueeze(0).unsqueeze(0)


def run_decoder_layer_forward(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    causal_mask: torch.Tensor,
    rotary_emb: torch.nn.Module | None,
) -> torch.Tensor:
    """Invoke an HF Gemma / Llama / Qwen decoder layer compatibly across transformers versions."""
    kwargs: dict = {
        "attention_mask": causal_mask,
        "position_ids": position_ids,
        "use_cache": False,
    }
    if rotary_emb is not None:
        layer_type = getattr(layer, "attention_type", None)
        if layer_type is None:
            layer_cfg = getattr(layer, "config", None)
            layer_idx = getattr(layer, "layer_idx", None)
            layer_types = getattr(layer_cfg, "layer_types", None) if layer_cfg is not None else None
            if layer_types is not None and layer_idx is not None and layer_idx < len(layer_types):
                layer_type = layer_types[layer_idx]
        if layer_type is not None and isinstance(getattr(rotary_emb, "rope_type", None), dict):
            kwargs["position_embeddings"] = rotary_emb(
                hidden_states, position_ids, layer_type=layer_type
            )
        else:
            kwargs["position_embeddings"] = rotary_emb(hidden_states, position_ids)
    out = layer(hidden_states, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _apply_gemma_or_rms_norm(
    hidden: torch.Tensor,
    norm_weight: torch.Tensor,
    family_name: str,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply final RMSNorm (accounting for Gemma's `(1 + weight)` convention)."""
    h_fp32 = hidden.float()
    variance = h_fp32.pow(2).mean(-1, keepdim=True)
    normed = h_fp32 * torch.rsqrt(variance + eps)
    w = norm_weight.float()
    if family_name.startswith("gemma"):
        w = 1.0 + w
    return (normed * w).to(hidden.dtype)


@torch.no_grad()
def extract_teacher_logits_streaming(
    teacher_model_id: str,
    token_sequences: torch.Tensor,
    cache_dir: str | Path,
    top_k: int = 64,
    shard_size: int = 16,
    micro_batch_size: int = 2,
    device: str = "auto",
    dtype: str = "bfloat16",
    logit_chunk_size: int = 128,
) -> dict:
    """Stage 3b: Stream teacher layers once per shard to extract top-K log-probabilities to disk.

    Because an entire shard of `shard_size` sequences is pushed through layer `i` before
    loading layer `i+1`, the teacher checkpoint is only streamed from SSD once per shard.
    Peak VRAM stays bounded to 1 teacher layer + micro-batch activations.
    """
    t0 = time.time()
    out_dir = Path(cache_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = resolve_device(device)
    dt = resolve_dtype(dtype, dev)

    streamer = SafetensorsLayerStreamer(teacher_model_id)
    adapter = streamer.adapter
    aux = streamer.load_aux_weights(device="cpu", dtype=dt)

    embed_w = aux[adapter.embed_weight_name]
    norm_w = aux[adapter.norm_weight_name]
    lm_head_w = aux.get(adapter.lm_head_weight_name, embed_w)
    eps = float(getattr(adapter.text_config, "rms_norm_eps", 1e-6))
    final_softcap = getattr(adapter.text_config, "final_logit_softcapping", None)

    rotary_emb = adapter.build_rotary_emb()
    if rotary_emb is not None:
        rotary_emb = rotary_emb.to(device=dev)

    num_seqs, seq_len = token_sequences.shape
    shard_files: list[str] = []

    for shard_idx, start in enumerate(range(0, num_seqs, shard_size)):
        shard_path = out_dir / f"shard_{shard_idx:04d}.airbit_kd.zst"
        shard_files.append(shard_path.name)
        if shard_path.exists():
            continue

        seq_batch = token_sequences[start : start + shard_size].long()
        # Initial hidden states on CPU RAM: (N_shard, S, H)
        hidden_cpu = F.embedding(seq_batch, embed_w) * adapter.embedding_scale()
        position_ids_full = torch.arange(seq_len, device=dev).unsqueeze(0)
        causal_mask = _build_causal_mask(seq_len, dev, dt)

        # Stream teacher layers 0 .. L-1 once for the whole shard
        for layer_idx in range(adapter.num_layers):
            layer = streamer.load_decoder_layer(layer_idx, device=dev, dtype=dt)
            layer.eval()

            next_hidden_chunks = []
            for mb_start in range(0, hidden_cpu.shape[0], micro_batch_size):
                h_mb = hidden_cpu[mb_start : mb_start + micro_batch_size].to(device=dev, dtype=dt)
                pos_mb = position_ids_full.expand(h_mb.shape[0], -1)
                h_out = run_decoder_layer_forward(layer, h_mb, pos_mb, causal_mask, rotary_emb)
                next_hidden_chunks.append(h_out.cpu())

            hidden_cpu = torch.cat(next_hidden_chunks, dim=0)
            evict_memory(layer, next_hidden_chunks)

        # Apply final norm + chunked LM head + top-K log-softmax
        norm_w_dev = norm_w.to(device=dev, dtype=dt)
        lm_head_dev = lm_head_w.to(device=dev, dtype=dt)
        k_eff = min(top_k, lm_head_dev.shape[0])

        all_indices = torch.empty((hidden_cpu.shape[0], seq_len, k_eff), dtype=torch.int32)
        all_logprobs = torch.empty((hidden_cpu.shape[0], seq_len, k_eff), dtype=torch.float16)

        for i in range(hidden_cpu.shape[0]):
            h_seq = hidden_cpu[i].to(device=dev, dtype=dt)
            h_norm = _apply_gemma_or_rms_norm(h_seq, norm_w_dev, adapter.family_name, eps=eps)
            for c_start in range(0, seq_len, logit_chunk_size):
                c_end = min(seq_len, c_start + logit_chunk_size)
                logits = F.linear(h_norm[c_start:c_end], lm_head_dev).float()
                if final_softcap is not None and final_softcap > 0:
                    logits = torch.tanh(logits / final_softcap) * final_softcap
                log_probs = F.log_softmax(logits, dim=-1)
                top_vals, top_idx = torch.topk(log_probs, k=k_eff, dim=-1)
                all_indices[i, c_start:c_end] = top_idx.to(torch.int32).cpu()
                all_logprobs[i, c_start:c_end] = top_vals.to(torch.float16).cpu()

        evict_memory(norm_w_dev, lm_head_dev, hidden_cpu)

        save_logit_shard(
            TopKLogitShard(
                input_ids=seq_batch.to(torch.int32),
                topk_indices=all_indices,
                topk_logprobs=all_logprobs,
            ),
            shard_path,
        )

    total_bytes = sum((out_dir / name).stat().st_size for name in shard_files)
    index_payload = {
        "teacher_model_id": teacher_model_id,
        "num_sequences": int(num_seqs),
        "seq_len": int(seq_len),
        "top_k": int(top_k),
        "shards": shard_files,
        "total_cache_mb": round(total_bytes / (1024**2), 3),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "cache_index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    return index_payload
