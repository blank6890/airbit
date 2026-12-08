"""Model architecture adapters with first-class Gemma / Gemma 2 / Gemma 3 support."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class ModelAdapter(ABC):
    """Abstract adapter describing layer prefixes, linear targets, and block wiring."""

    def __init__(self, hf_config: Any, tensor_names: set[str] | None = None) -> None:
        self.hf_config = hf_config
        self.tensor_names = tensor_names or set()
        self.text_config = self._extract_text_config(hf_config)

    @staticmethod
    def _extract_text_config(hf_config: Any) -> Any:
        return getattr(hf_config, "text_config", hf_config)

    @property
    @abstractmethod
    def family_name(self) -> str:
        ...

    @property
    def num_layers(self) -> int:
        return int(self.text_config.num_hidden_layers)

    @property
    def hidden_size(self) -> int:
        return int(self.text_config.hidden_size)

    @property
    def vocab_size(self) -> int:
        return int(self.text_config.vocab_size)

    @property
    def tie_word_embeddings(self) -> bool:
        return bool(getattr(self.text_config, "tie_word_embeddings", True))

    @property
    @abstractmethod
    def base_prefix(self) -> str:
        """Prefix before `embed_tokens`, `layers.{i}`, `norm` (e.g., 'model.' or 'language_model.model.')."""

    @property
    def embed_weight_name(self) -> str:
        return f"{self.base_prefix}embed_tokens.weight"

    @property
    def norm_weight_name(self) -> str:
        return f"{self.base_prefix}norm.weight"

    @property
    def lm_head_weight_name(self) -> str:
        if f"{self.base_prefix.removesuffix('model.')}lm_head.weight" in self.tensor_names:
            return f"{self.base_prefix.removesuffix('model.')}lm_head.weight"
        return "lm_head.weight"

    def layer_prefix(self, layer_idx: int) -> str:
        return f"{self.base_prefix}layers.{layer_idx}."

    @property
    def target_linear_suffixes(self) -> tuple[str, ...]:
        """Linear projection sub-modules inside each decoder layer to compress with LittleBit."""
        return (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )

    def embedding_scale(self) -> float:
        return 1.0

    def is_target_linear_weight(self, local_tensor_name: str) -> bool:
        """Check whether a layer-local tensor name (e.g., 'self_attn.q_proj.weight') should be compressed."""
        if not local_tensor_name.endswith(".weight"):
            return False
        mod_name = local_tensor_name[: -len(".weight")]
        return mod_name in self.target_linear_suffixes

    def build_decoder_layer(self, layer_idx: int) -> nn.Module:
        """Instantiate a single empty HF decoder layer on CPU."""
        raise NotImplementedError

    def build_rotary_emb(self) -> nn.Module | None:
        """Instantiate the model-level rotary embedding module if the architecture uses one."""
        return None


class GemmaAdapter(ModelAdapter):
    """First-class adapter for Gemma, Gemma 2, and Gemma 3 (both text-only and multimodal checkpoints)."""

    @property
    def family_name(self) -> str:
        return str(getattr(self.hf_config, "model_type", "gemma2"))

    @property
    def base_prefix(self) -> str:
        # Multimodal Gemma 3 (4B/12B/27B) nests the LLM under `language_model.model.`
        for name in self.tensor_names:
            if name.startswith("language_model.model.layers."):
                return "language_model.model."
            if name.startswith("model.layers."):
                return "model."
        if getattr(self.hf_config, "model_type", "") == "gemma3" and hasattr(self.hf_config, "text_config"):
            return "language_model.model."
        return "model."

    def embedding_scale(self) -> float:
        # Gemma / Gemma 2 / Gemma 3 multiply token embeddings by sqrt(hidden_size)
        return math.sqrt(self.hidden_size)

    def build_decoder_layer(self, layer_idx: int) -> nn.Module:
        model_type = getattr(self.text_config, "model_type", self.family_name)
        if model_type in ("gemma3", "gemma3_text"):
            from transformers.models.gemma3.modeling_gemma3 import Gemma3DecoderLayer

            return Gemma3DecoderLayer(self.text_config, layer_idx=layer_idx)
        if model_type == "gemma2":
            from transformers.models.gemma2.modeling_gemma2 import Gemma2DecoderLayer

            return Gemma2DecoderLayer(self.text_config, layer_idx=layer_idx)
        from transformers.models.gemma.modeling_gemma import GemmaDecoderLayer

        return GemmaDecoderLayer(self.text_config, layer_idx=layer_idx)

    def build_rotary_emb(self) -> nn.Module | None:
        model_type = getattr(self.text_config, "model_type", self.family_name)
        if model_type in ("gemma3", "gemma3_text"):
            from transformers.models.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding

            return Gemma3RotaryEmbedding(config=self.text_config)
        if model_type == "gemma2":
            from transformers.models.gemma2.modeling_gemma2 import Gemma2RotaryEmbedding

            return Gemma2RotaryEmbedding(config=self.text_config)
        from transformers.models.gemma.modeling_gemma import GemmaRotaryEmbedding

        return GemmaRotaryEmbedding(config=self.text_config)


class GenericCausalLMAdapter(ModelAdapter):
    """Fallback adapter for Llama / Qwen / Mistral / Phi decoder-only HF checkpoints."""

    @property
    def family_name(self) -> str:
        return str(getattr(self.hf_config, "model_type", "generic"))

    @property
    def base_prefix(self) -> str:
        for name in self.tensor_names:
            if name.startswith("model.layers."):
                return "model."
        return "model."

    def build_decoder_layer(self, layer_idx: int) -> nn.Module:
        from transformers import AutoModelForCausalLM

        # Build lightweight 1-layer meta skeleton if architecture isn't Gemma
        cfg = self.text_config
        orig_layers = cfg.num_hidden_layers
        cfg.num_hidden_layers = 1
        try:
            with torch.device("meta"):
                model = AutoModelForCausalLM.from_config(cfg)
            layer = model.model.layers[0].to_empty(device="cpu")
        finally:
            cfg.num_hidden_layers = orig_layers
        return layer

    def build_rotary_emb(self) -> nn.Module | None:
        """Instantiate the architecture's own model-level RoPE module (Llama/Qwen/Mistral/Phi...).

        Current transformers decoder layers take precomputed ``position_embeddings`` instead of
        owning a rotary module, so streamed layers need the model-level one. The class is found on a
        zero-memory meta skeleton, then built for real on CPU (its ``inv_freq`` buffer is tiny).
        """
        from transformers import AutoModelForCausalLM

        cfg = self.text_config
        orig_layers = cfg.num_hidden_layers
        cfg.num_hidden_layers = 1
        try:
            with torch.device("meta"):
                skeleton = AutoModelForCausalLM.from_config(cfg)
        finally:
            cfg.num_hidden_layers = orig_layers
        rotary = getattr(getattr(skeleton, "model", skeleton), "rotary_emb", None)
        if rotary is None:
            return None  # Older architectures whose layers own their rotary embedding
        return type(rotary)(config=cfg)


def get_model_adapter(hf_config: Any, tensor_names: set[str] | None = None) -> ModelAdapter:
    """Select the appropriate architecture adapter from Hugging Face config."""
    model_type = str(getattr(hf_config, "model_type", "")).lower()
    if model_type in ("gemma", "gemma2", "gemma3", "gemma3_text"):
        return GemmaAdapter(hf_config, tensor_names=tensor_names)
    return GenericCausalLMAdapter(hf_config, tensor_names=tensor_names)
