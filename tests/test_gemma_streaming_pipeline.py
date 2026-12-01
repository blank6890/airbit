"""End-to-end integration test on a tiny real Hugging Face Gemma2ForCausalLM checkpoint.

Verifies the full AirBit 5-stage pipeline:
  Stage 1-2: Streaming LittleBit-2 conversion (with resume check)
  Stage 3a:  Streaming 1-block-at-a-time MSE + cosine distillation
  Stage 3b:  Single-pass streaming offline top-K teacher logit caching
  Stage 4:   End-to-end QAT with chunked KL loss
  Stage 5:   uint8 bit-packing + HF CausalLM assembly + perplexity/generation benchmark
"""

from pathlib import Path

import torch
from transformers import Gemma2Config, Gemma2ForCausalLM, Gemma3ForCausalLM, Gemma3TextConfig

from airbit.core.config import CompressionConfig, DistillConfig, QATConfig
from airbit.eval.benchmark import evaluate_causal_lm
from airbit.io.logit_cache import extract_teacher_logits_streaming
from airbit.io.model_io import load_airbit_causal_lm, pack_airbit_checkpoint, stream_convert_model
from airbit.io.streamer import SafetensorsLayerStreamer
from airbit.train.blockwise import run_blockwise_distillation
from airbit.train.qat_trainer import run_offline_qat


def _create_tiny_gemma2_checkpoint(save_dir: Path) -> Path:
    torch.manual_seed(123)
    cfg = Gemma2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        sliding_window=64,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    model = Gemma2ForCausalLM(cfg)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir), safe_serialization=True)
    return save_dir


def test_full_gemma2_airbit_pipeline_end_to_end(tmp_path: Path) -> None:
    teacher_dir = _create_tiny_gemma2_checkpoint(tmp_path / "teacher_gemma2")
    stage2_dir = tmp_path / "stage2_convert"
    stage3a_dir = tmp_path / "stage3a_distill"
    cache_dir = tmp_path / "stage3b_logits"
    stage4_dir = tmp_path / "stage4_qat"
    packed_dir = tmp_path / "stage5_packed"

    # Verify zero-duplication safetensors streamer & GemmaAdapter detection
    streamer = SafetensorsLayerStreamer(str(teacher_dir))
    assert streamer.adapter.family_name == "gemma2"
    assert streamer.adapter.num_layers == 2
    assert streamer.estimate_total_params() > 0

    # Stage 1-2: Streaming LittleBit-2 conversion
    conv_cfg = CompressionConfig(
        model_id=str(teacher_dir),
        output_dir=str(stage2_dir),
        target_bpw=0.6,
        use_itq=True,
        itq_iters=15,
        svid_iters=2,
        align_rank_to=16,
        min_rank=16,
        device="cpu",
        storage_dtype="float32",
    )
    conv_summary = stream_convert_model(conv_cfg)
    assert conv_summary["layers_converted"] == 2
    assert (stage2_dir / "layers" / "layer_0000.safetensors").exists()
    assert (stage2_dir / "layers" / "layer_0001.safetensors").exists()

    # Verify resumability (re-running should skip completed layers cleanly)
    conv_resume = stream_convert_model(conv_cfg)
    assert conv_resume["layers_converted"] == 2

    # Shared tiny calibration sequences
    torch.manual_seed(99)
    tokens = torch.randint(1, 250, (8, 24), dtype=torch.long)

    # Stage 3a: Streaming block-wise local MSE distillation
    distill_cfg = DistillConfig(
        teacher_model_id=str(teacher_dir),
        student_dir=str(stage2_dir),
        output_dir=str(stage3a_dir),
        num_samples=8,
        seq_len=24,
        batch_size=4,
        epochs_per_block=3,
        lr=1e-2,
        device="cpu",
        dtype="float32",
    )
    distill_summary = run_blockwise_distillation(distill_cfg, token_sequences=tokens)
    assert distill_summary["layers_distilled"] == 2

    # Stage 3b: Offline top-K teacher logit cache (streaming)
    cache_summary = extract_teacher_logits_streaming(
        teacher_model_id=str(teacher_dir),
        token_sequences=tokens,
        cache_dir=cache_dir,
        top_k=16,
        shard_size=4,
        micro_batch_size=2,
        device="cpu",
        dtype="float32",
        logit_chunk_size=12,
    )
    assert len(cache_summary["shards"]) == 2
    assert (cache_dir / "cache_index.json").exists()

    # Stage 4: End-to-end QAT with chunked KL loss
    qat_cfg = QATConfig(
        student_dir=str(stage3a_dir),
        logit_cache_dir=str(cache_dir),
        output_dir=str(stage4_dir),
        max_steps=3,
        lr=5e-3,
        batch_size=2,
        grad_accum_steps=1,
        chunk_size=8,
        gradient_checkpointing=False,
        device="cpu",
        dtype="float32",
    )
    qat_summary = run_offline_qat(qat_cfg)
    assert qat_summary["steps"] == 3
    assert qat_summary["final_loss"] is not None

    # Stage 5: Bit-pack into compact uint8 checkpoint
    pack_stats = pack_airbit_checkpoint(stage4_dir, packed_dir)
    assert pack_stats["packed_layers"] == 2
    assert pack_stats["binary_mb"] > 0

    # Assemble packed HF Gemma2ForCausalLM and verify forward, eval, and generate()
    packed_model = load_airbit_causal_lm(packed_dir, device="cpu", dtype="float32", packed=True)
    bench = evaluate_causal_lm(packed_model, tokens[:2], device=torch.device("cpu"), gen_tokens=6)
    assert bench.perplexity > 0 and bench.perplexity < 1e6
    assert bench.decode_tok_per_sec > 0

    # Verify packed checkpoint is actually smaller on disk than QAT checkpoint
    qat_layer_size = (stage4_dir / "layers" / "layer_0000.safetensors").stat().st_size
    packed_layer_size = (packed_dir / "layers" / "layer_0000.safetensors").stat().st_size
    assert packed_layer_size < qat_layer_size


def test_gemma3_streaming_convert_distill_and_pack(tmp_path: Path) -> None:
    """Verify first-class Gemma 3 (`gemma3_text`) streaming conversion, distillation, packing, and inference."""
    torch.manual_seed(321)
    teacher_dir = tmp_path / "teacher_gemma3"
    cfg = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        sliding_window=64,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    model = Gemma3ForCausalLM(cfg)
    teacher_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(teacher_dir), safe_serialization=True)

    stage2_dir = tmp_path / "gemma3_stage2"
    stage3a_dir = tmp_path / "gemma3_stage3a"
    packed_dir = tmp_path / "gemma3_packed"

    streamer = SafetensorsLayerStreamer(str(teacher_dir))
    assert streamer.adapter.family_name == "gemma3_text"
    assert streamer.adapter.num_layers == 2

    conv_cfg = CompressionConfig(
        model_id=str(teacher_dir),
        output_dir=str(stage2_dir),
        target_bpw=0.5,
        use_itq=True,
        itq_iters=10,
        svid_iters=2,
        align_rank_to=16,
        min_rank=16,
        device="cpu",
        storage_dtype="float32",
    )
    assert stream_convert_model(conv_cfg)["layers_converted"] == 2

    tokens = torch.randint(1, 250, (4, 16), dtype=torch.long)
    distill_cfg = DistillConfig(
        teacher_model_id=str(teacher_dir),
        student_dir=str(stage2_dir),
        output_dir=str(stage3a_dir),
        num_samples=4,
        seq_len=16,
        batch_size=2,
        epochs_per_block=2,
        lr=1e-2,
        device="cpu",
        dtype="float32",
    )
    assert run_blockwise_distillation(distill_cfg, token_sequences=tokens)["layers_distilled"] == 2

    pack_stats = pack_airbit_checkpoint(stage3a_dir, packed_dir)
    assert pack_stats["packed_layers"] == 2

    packed_model = load_airbit_causal_lm(packed_dir, device="cpu", dtype="float32", packed=True)
    bench = evaluate_causal_lm(packed_model, tokens[:2], device=torch.device("cpu"), gen_tokens=4)
    assert bench.perplexity > 0 and bench.perplexity < 1e6

