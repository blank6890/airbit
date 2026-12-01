"""Zero-duplication AirLLM-style layer-by-layer safetensors streamer."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig

from airbit.core.registry import ModelAdapter, get_model_adapter


def evict_memory(*objects: Any) -> None:
    """Release tensors/modules and force Python + CUDA allocator cleanup."""
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_model_dir(model_id_or_path: str) -> Path:
    """Resolve a local path or download safetensors/config files from Hugging Face Hub."""
    local = Path(model_id_or_path)
    if local.exists():
        return local.resolve()
    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=model_id_or_path,
        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model"],
    )
    return Path(downloaded).resolve()


class SafetensorsLayerStreamer:
    """Streams individual transformer layers directly from HF safetensors shards with zero disk duplication."""

    def __init__(self, model_id_or_path: str) -> None:
        self.model_dir = resolve_model_dir(model_id_or_path)
        self.hf_config = AutoConfig.from_pretrained(str(self.model_dir))
        self.weight_map = self._build_weight_map()
        self.adapter: ModelAdapter = get_model_adapter(
            self.hf_config,
            tensor_names=set(self.weight_map.keys()),
        )

    def _build_weight_map(self) -> dict[str, Path]:
        index_file = self.model_dir / "model.safetensors.index.json"
        if index_file.exists():
            data = json.loads(index_file.read_text(encoding="utf-8"))
            return {
                tensor_name: (self.model_dir / rel_file).resolve()
                for tensor_name, rel_file in data["weight_map"].items()
            }

        single_file = self.model_dir / "model.safetensors"
        if single_file.exists():
            with safe_open(str(single_file), framework="pt", device="cpu") as f:
                return {k: single_file.resolve() for k in f.keys()}

        # Fallback: scan all *.safetensors files in directory
        weight_map: dict[str, Path] = {}
        for sf in sorted(self.model_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for k in f.keys():
                    weight_map[k] = sf.resolve()
        if not weight_map:
            raise FileNotFoundError(
                f"No .safetensors checkpoints found in {self.model_dir}. "
                "AirBit streams directly from safetensors shards."
            )
        return weight_map

    def _load_tensors(
        self,
        tensor_names: list[str],
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Group requested tensors by shard file and read only those slices."""
        by_shard: dict[Path, list[str]] = {}
        for name in tensor_names:
            shard = self.weight_map.get(name)
            if shard is not None:
                by_shard.setdefault(shard, []).append(name)

        # safetensors supports device="cpu" or "cuda:0" directly; load on cpu then move if needed
        load_dev = "cpu"
        result: dict[str, torch.Tensor] = {}
        for shard_path, names in by_shard.items():
            with safe_open(str(shard_path), framework="pt", device=load_dev) as f:
                for name in names:
                    t = f.get_tensor(name)
                    if dtype is not None and t.is_floating_point():
                        t = t.to(dtype=dtype)
                    if str(device) != "cpu":
                        t = t.to(device=device)
                    result[name] = t
        return result

    def list_layer_tensor_names(self, layer_idx: int) -> list[str]:
        prefix = self.adapter.layer_prefix(layer_idx)
        return [k for k in self.weight_map.keys() if k.startswith(prefix)]

    def load_layer_state_dict(
        self,
        layer_idx: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Load weights for transformer layer `layer_idx` with the layer prefix stripped."""
        prefix = self.adapter.layer_prefix(layer_idx)
        full_names = self.list_layer_tensor_names(layer_idx)
        loaded = self._load_tensors(full_names, device=device, dtype=dtype)
        return {k[len(prefix) :]: v for k, v in loaded.items()}

    def load_decoder_layer(
        self,
        layer_idx: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> nn.Module:
        """Instantiate and populate a single HF decoder layer on `device`."""
        layer = self.adapter.build_decoder_layer(layer_idx)
        state = self.load_layer_state_dict(layer_idx, device="cpu", dtype=dtype)
        missing, unexpected = layer.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading layer {layer_idx}: {unexpected[:5]}")
        if missing:
            # Allow buffers like inv_freq that aren't serialized in checkpoints
            non_buffer_missing = [m for m in missing if not m.endswith("inv_freq")]
            if non_buffer_missing:
                raise RuntimeError(f"Missing keys loading layer {layer_idx}: {non_buffer_missing[:5]}")
        if dtype is not None:
            layer = layer.to(dtype=dtype)
        return layer.to(device=device)

    def load_aux_weights(
        self,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Load non-layer weights: embed_tokens, final norm, and lm_head (if untied)."""
        wanted = [
            self.adapter.embed_weight_name,
            self.adapter.norm_weight_name,
        ]
        if self.adapter.lm_head_weight_name in self.weight_map:
            wanted.append(self.adapter.lm_head_weight_name)
        return self._load_tensors(wanted, device=device, dtype=dtype)

    def estimate_total_params(self) -> int:
        """Compute exact parameter count by inspecting safetensors metadata headers (zero RAM load)."""
        by_shard: dict[Path, list[str]] = {}
        for name, shard in self.weight_map.items():
            by_shard.setdefault(shard, []).append(name)

        total = 0
        for shard_path, names in by_shard.items():
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for name in names:
                    s = f.get_slice(name)
                    shape = s.get_shape()
                    n = 1
                    for dim in shape:
                        n *= dim
                    total += n
        return total
