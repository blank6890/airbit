"""Generic (non-Gemma) adapter: streamed layer-by-layer forward must match the reference HF model."""

from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from airbit.io.logit_cache import extract_teacher_logits_streaming, iter_logit_cache_shards


def test_streamed_llama_teacher_logprobs_match_reference_model(tmp_path: Path) -> None:
    torch.manual_seed(58)
    cfg = LlamaConfig(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg).eval()
    teacher_dir = tmp_path / "llama"
    model.save_pretrained(str(teacher_dir), safe_serialization=True)
    tokens = torch.randint(0, 96, (2, 12))

    extract_teacher_logits_streaming(
        teacher_model_id=str(teacher_dir), token_sequences=tokens, cache_dir=tmp_path / "cache",
        top_k=8, shard_size=2, micro_batch_size=2, device="cpu", dtype="float32",
    )
    shard = next(iter_logit_cache_shards(tmp_path / "cache"))
    with torch.no_grad():
        ref_logp = F.log_softmax(model(input_ids=tokens).logits.float(), dim=-1)

    assert torch.equal(shard.input_ids, tokens)
    ref_at_cached = ref_logp.gather(-1, shard.topk_indices.long())
    assert torch.allclose(shard.topk_logprobs.float(), ref_at_cached, atol=2e-3)
