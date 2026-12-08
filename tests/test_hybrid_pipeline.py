"""End-to-end AirBit-IQ hybrid pipeline tests (imatrix, mixed-precision presets, INT4/INT8 aux quant)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import Gemma2Config, Gemma2ForCausalLM, LlamaConfig, LlamaForCausalLM

from airbit.cli import _parse_hf_dataset_spec
from airbit.core.config import CompressionConfig, DistillConfig, QATConfig, resolve_projection_spec
from airbit.eval.benchmark import evaluate_causal_lm
from airbit.io.logit_cache import extract_teacher_logits_streaming
from airbit.io.model_io import load_airbit_causal_lm, pack_airbit_checkpoint, stream_convert_model
from airbit.quant.aux_quant import QuantizedEmbedding, QuantizedLMHead
from airbit.quant.group_quant import GroupQuantLinear
from airbit.quant.imatrix import collect_imatrix_streaming
from airbit.quant.littlebit_linear import LittleBitLinear
from airbit.train.blockwise import run_blockwise_distillation
from airbit.train.qat_trainer import run_offline_qat


def _create_tiny_gemma2(save_dir: Path, num_layers: int = 3) -> Path:
    torch.manual_seed(2025)
    cfg = Gemma2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=num_layers,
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


def _create_tiny_llama(save_dir: Path, num_layers: int = 3) -> Path:
    torch.manual_seed(2026)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir), safe_serialization=True)
    return save_dir


def _dir_safetensors_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*.safetensors"))


def test_resolve_projection_spec_presets() -> None:
    base_cfg = CompressionConfig(
        model_id="dummy",
        output_dir="out",
        target_bpw=0.5,
        align_rank_to=16,
        min_rank=16,
        group_size=64,
        lora_rank=8,
    )

    # Pure littlebit
    lb_spec = resolve_projection_spec("littlebit", 1, 4, "mlp.gate_proj", base_cfg, 256, 128)
    assert lb_spec["type"] == "littlebit"
    assert lb_spec["rank"] >= 16
    assert lb_spec["lora_rank"] == 8

    # hybrid_3gb: edge=4-bit, middle attn=3-bit, middle MLP=2-bit (down_proj=3-bit if bpw>=2.5)
    assert resolve_projection_spec("hybrid_3gb", 0, 4, "self_attn.q_proj", base_cfg, 128, 128)["bits"] == 4
    assert resolve_projection_spec("hybrid_3gb", 3, 4, "mlp.up_proj", base_cfg, 256, 128)["bits"] == 4
    attn_3gb = resolve_projection_spec("hybrid_3gb", 1, 4, "self_attn.k_proj", base_cfg, 64, 128)
    assert attn_3gb["type"] == "group_quant" and attn_3gb["bits"] == 3 and attn_3gb["group_size"] == 64
    gate_3gb = resolve_projection_spec("hybrid_3gb", 1, 4, "mlp.gate_proj", base_cfg, 256, 128)
    assert gate_3gb["type"] == "group_quant" and gate_3gb["bits"] == 2 and gate_3gb["group_size"] == 32
    down_low = resolve_projection_spec("hybrid_3gb", 1, 4, "mlp.down_proj", base_cfg, 128, 256)
    assert down_low["bits"] == 2 and down_low["group_size"] == 32

    hi_cfg = CompressionConfig(model_id="dummy", output_dir="out", target_bpw=2.5, group_size=64)
    down_hi = resolve_projection_spec("hybrid_3gb", 1, 4, "mlp.down_proj", hi_cfg, 128, 256)
    assert down_hi["bits"] == 3 and down_hi["group_size"] == 32

    # hybrid_compact: edge=3-bit, middle attn=2-bit, middle MLP=littlebit (bpw >= 0.75 when target_bpw <= 0.5)
    assert resolve_projection_spec("hybrid_compact", 0, 4, "mlp.gate_proj", base_cfg, 256, 128)["bits"] == 3
    assert resolve_projection_spec("hybrid_compact", 3, 4, "self_attn.o_proj", base_cfg, 128, 128)["bits"] == 3
    attn_cmp = resolve_projection_spec("hybrid_compact", 1, 4, "self_attn.v_proj", base_cfg, 64, 128)
    assert attn_cmp["type"] == "group_quant" and attn_cmp["bits"] == 2 and attn_cmp["group_size"] == 32
    mlp_cmp = resolve_projection_spec("hybrid_compact", 1, 4, "mlp.down_proj", base_cfg, 128, 256)
    assert mlp_cmp["type"] == "littlebit" and mlp_cmp["target_bpw"] == 0.75

    with pytest.raises(ValueError, match="Unknown quant_preset"):
        resolve_projection_spec("invalid_preset", 0, 2, "self_attn.q_proj", base_cfg, 64, 64)


def test_parse_hf_dataset_spec() -> None:
    assert _parse_hf_dataset_spec("Salesforce/wikitext:wikitext-2-raw-v1:train") == (
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        "train",
    )
    assert _parse_hf_dataset_spec("HuggingFaceFW/fineweb-edu:sample-10BT") == (
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        "train",
    )
    assert _parse_hf_dataset_spec("roneneldan/TinyStories") == ("roneneldan/TinyStories", None, "train")


@pytest.mark.parametrize(
    ("preset", "embed_bits"),
    [
        ("hybrid_3gb", 4),
        ("hybrid_compact", 8),
    ],
)
def test_gemma2_tied_hybrid_5stage_pipeline(tmp_path: Path, preset: str, embed_bits: int) -> None:
    """Full 5-stage AirBit-IQ pipeline on tiny Gemma2 (tied embeddings + sqrt(H) embed_scale)."""
    teacher_dir = _create_tiny_gemma2(tmp_path / "teacher_gemma2", num_layers=3)
    imatrix_file = tmp_path / "imatrix.safetensors"
    stage2_dir = tmp_path / "stage2"
    stage3a_dir = tmp_path / "stage3a"
    cache_dir = tmp_path / "cache"
    stage4_dir = tmp_path / "stage4"
    packed_dir = tmp_path / "packed"

    torch.manual_seed(11)
    tokens = torch.randint(1, 250, (6, 20), dtype=torch.long)

    # Stage 0: Streaming imatrix
    im_summary = collect_imatrix_streaming(
        model_id=str(teacher_dir),
        token_sequences=tokens,
        out_path=imatrix_file,
        batch_size=3,
        device="cpu",
        dtype="float32",
    )
    assert imatrix_file.exists()
    assert im_summary["num_layers"] == 3

    # Stage 1-2: Streaming hybrid conversion with imatrix
    conv_cfg = CompressionConfig(
        model_id=str(teacher_dir),
        output_dir=str(stage2_dir),
        target_bpw=0.5,
        quant_preset=preset,
        imatrix_path=str(imatrix_file),
        group_size=32,
        itq_iters=10,
        svid_iters=2,
        align_rank_to=16,
        min_rank=16,
        device="cpu",
        storage_dtype="float32",
    )
    conv_summary = stream_convert_model(conv_cfg)
    assert conv_summary["layers_converted"] == 3
    manifest = json.loads((stage2_dir / "airbit_manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["layer_specs"].keys()) == {"0", "1", "2"}
    if preset == "hybrid_3gb":
        assert manifest["layer_specs"]["0"]["self_attn.q_proj"]["bits"] == 4
        assert manifest["layer_specs"]["1"]["self_attn.q_proj"]["bits"] == 3
        assert manifest["layer_specs"]["1"]["mlp.gate_proj"]["bits"] == 2
    else:
        assert manifest["layer_specs"]["0"]["self_attn.q_proj"]["bits"] == 3
        assert manifest["layer_specs"]["1"]["self_attn.q_proj"]["bits"] == 2
        assert manifest["layer_specs"]["1"]["mlp.gate_proj"]["type"] == "littlebit"

    # Stage 3a: Streaming block-wise distillation over mixed GroupQuant + LittleBit blocks
    distill_summary = run_blockwise_distillation(
        DistillConfig(
            teacher_model_id=str(teacher_dir),
            student_dir=str(stage2_dir),
            output_dir=str(stage3a_dir),
            num_samples=6,
            seq_len=20,
            batch_size=3,
            epochs_per_block=2,
            lr=1e-2,
            device="cpu",
            dtype="float32",
        ),
        token_sequences=tokens,
    )
    assert distill_summary["layers_distilled"] == 3

    # Stage 3b: Offline top-K teacher logit cache
    cache_summary = extract_teacher_logits_streaming(
        teacher_model_id=str(teacher_dir),
        token_sequences=tokens,
        cache_dir=cache_dir,
        top_k=16,
        shard_size=3,
        micro_batch_size=3,
        device="cpu",
        dtype="float32",
        logit_chunk_size=10,
    )
    assert len(cache_summary["shards"]) == 2

    # Stage 4: End-to-end QAT
    qat_summary = run_offline_qat(
        QATConfig(
            student_dir=str(stage3a_dir),
            logit_cache_dir=str(cache_dir),
            output_dir=str(stage4_dir),
            max_steps=3,
            lr=3e-3,
            batch_size=2,
            grad_accum_steps=1,
            chunk_size=10,
            gradient_checkpointing=False,
            device="cpu",
            dtype="float32",
        )
    )
    assert qat_summary["steps"] == 3
    assert qat_summary["final_loss"] is not None

    # Stage 5: Bit-pack layers + INT4/INT8 quantized tied embeddings
    pack_stats = pack_airbit_checkpoint(
        stage4_dir,
        packed_dir,
        embed_bits=embed_bits,
        embed_group_size=32,
    )
    assert pack_stats["packed_layers"] == 3
    assert pack_stats["embed_bits"] == embed_bits
    assert pack_stats["binary_mb"] > 0

    packed_manifest = json.loads((packed_dir / "airbit_manifest.json").read_text(encoding="utf-8"))
    assert packed_manifest["aux_quant"]["bits"] == embed_bits
    assert packed_manifest["aux_quant"]["tied"] is True

    # Packed checkpoint must be smaller on disk than QAT checkpoint (both layers and aux!)
    assert _dir_safetensors_bytes(packed_dir) < _dir_safetensors_bytes(stage4_dir)
    assert (packed_dir / "aux_weights.safetensors").stat().st_size < (
        stage4_dir / "aux_weights.safetensors"
    ).stat().st_size

    # Load packed HF CausalLM and verify structure, tied identity, embed_scale, eval, and generate()
    packed_model = load_airbit_causal_lm(packed_dir, device="cpu", dtype="float32", packed=True)
    assert isinstance(packed_model.model.embed_tokens, QuantizedEmbedding)
    assert isinstance(packed_model.lm_head, QuantizedLMHead)
    assert packed_model.lm_head.qweight is packed_model.model.embed_tokens.qweight
    assert packed_model.lm_head.scales is packed_model.model.embed_tokens.scales
    assert packed_model.lm_head.zeros is packed_model.model.embed_tokens.zeros

    # Verify Gemma2 embed_scale = sqrt(hidden_size) is preserved and matches teacher embedding scale
    expected_scale = math.sqrt(128)
    assert packed_model.model.embed_tokens.embed_scale == pytest.approx(expected_scale, rel=1e-5)

    teacher_model = Gemma2ForCausalLM.from_pretrained(str(teacher_dir))
    teacher_model.eval()
    probe_ids = tokens[:1, :8]
    with torch.no_grad():
        teacher_emb = teacher_model.model.embed_tokens(probe_ids).float()
        student_emb = packed_model.model.embed_tokens(probe_ids).float()
    # INT4/INT8 quantized Gemma2 embeddings should stay close to teacher embeddings (not off by sqrt(H)!)
    rel_emb_err = (student_emb - teacher_emb).norm() / teacher_emb.norm()
    assert float(rel_emb_err.item()) < (0.12 if embed_bits == 4 else 0.02)

    # Verify layer module types
    assert isinstance(packed_model.model.layers[0].self_attn.q_proj, GroupQuantLinear)
    assert packed_model.model.layers[0].self_attn.q_proj.is_packed
    if preset == "hybrid_compact":
        assert isinstance(packed_model.model.layers[1].mlp.gate_proj, LittleBitLinear)
        assert packed_model.model.layers[1].mlp.gate_proj.is_packed
    else:
        assert isinstance(packed_model.model.layers[1].mlp.gate_proj, GroupQuantLinear)
        assert packed_model.model.layers[1].mlp.gate_proj.is_packed

    bench = evaluate_causal_lm(packed_model, tokens[:2], device=torch.device("cpu"), gen_tokens=5)
    assert 0 < bench.perplexity < 1e6
    assert bench.decode_tok_per_sec > 0

    with torch.no_grad():
        gen_out = packed_model.generate(input_ids=tokens[:1, :6], max_new_tokens=4, do_sample=False)
    assert gen_out.shape == (1, 10)

    # Verify transparent packed -> QAT reload works cleanly
    unpacked_model = load_airbit_causal_lm(packed_dir, device="cpu", dtype="float32", packed=False)
    assert not unpacked_model.model.layers[0].self_attn.q_proj.is_packed
    assert not unpacked_model.model.layers[1].mlp.gate_proj.is_packed
    with torch.no_grad():
        logits_packed = packed_model(input_ids=probe_ids).logits
        logits_unpacked = unpacked_model(input_ids=probe_ids).logits
    assert torch.allclose(logits_packed, logits_unpacked, atol=1e-4)


@pytest.mark.parametrize(
    ("preset", "embed_bits"),
    [
        ("hybrid_compact", 4),
        ("hybrid_3gb", 8),
    ],
)
def test_llama_untied_hybrid_5stage_pipeline(tmp_path: Path, preset: str, embed_bits: int) -> None:
    """Full 5-stage AirBit-IQ pipeline on tiny Llama (untied embeddings & untied LM head)."""
    teacher_dir = _create_tiny_llama(tmp_path / "teacher_llama", num_layers=3)
    imatrix_file = tmp_path / "imatrix_llama.safetensors"
    stage2_dir = tmp_path / "stage2"
    stage3a_dir = tmp_path / "stage3a"
    cache_dir = tmp_path / "cache"
    stage4_dir = tmp_path / "stage4"
    packed_dir = tmp_path / "packed"

    torch.manual_seed(22)
    tokens = torch.randint(1, 250, (6, 20), dtype=torch.long)

    collect_imatrix_streaming(
        model_id=str(teacher_dir),
        token_sequences=tokens,
        out_path=imatrix_file,
        batch_size=3,
        device="cpu",
        dtype="float32",
    )

    stream_convert_model(
        CompressionConfig(
            model_id=str(teacher_dir),
            output_dir=str(stage2_dir),
            target_bpw=0.5,
            quant_preset=preset,
            imatrix_path=str(imatrix_file),
            group_size=32,
            itq_iters=10,
            svid_iters=2,
            align_rank_to=16,
            min_rank=16,
            device="cpu",
            storage_dtype="float32",
        )
    )

    run_blockwise_distillation(
        DistillConfig(
            teacher_model_id=str(teacher_dir),
            student_dir=str(stage2_dir),
            output_dir=str(stage3a_dir),
            num_samples=6,
            seq_len=20,
            batch_size=3,
            epochs_per_block=2,
            lr=1e-2,
            device="cpu",
            dtype="float32",
        ),
        token_sequences=tokens,
    )

    extract_teacher_logits_streaming(
        teacher_model_id=str(teacher_dir),
        token_sequences=tokens,
        cache_dir=cache_dir,
        top_k=16,
        shard_size=3,
        micro_batch_size=3,
        device="cpu",
        dtype="float32",
        logit_chunk_size=10,
    )

    run_offline_qat(
        QATConfig(
            student_dir=str(stage3a_dir),
            logit_cache_dir=str(cache_dir),
            output_dir=str(stage4_dir),
            max_steps=3,
            lr=3e-3,
            batch_size=2,
            grad_accum_steps=1,
            chunk_size=10,
            gradient_checkpointing=False,
            device="cpu",
            dtype="float32",
        )
    )

    pack_stats = pack_airbit_checkpoint(
        stage4_dir,
        packed_dir,
        embed_bits=embed_bits,
        embed_group_size=32,
    )
    assert pack_stats["packed_layers"] == 3
    assert pack_stats["embed_bits"] == embed_bits
    assert _dir_safetensors_bytes(packed_dir) < _dir_safetensors_bytes(stage4_dir)

    packed_manifest = json.loads((packed_dir / "airbit_manifest.json").read_text(encoding="utf-8"))
    assert packed_manifest["aux_quant"]["tied"] is False
    assert packed_manifest["aux_quant"]["bits"] == embed_bits

    # Verify both embed_tokens and lm_head quantized keys exist in aux_weights.safetensors
    aux_sd = load_file(str(packed_dir / "aux_weights.safetensors"), device="cpu")
    assert "model.embed_tokens.qweight" in aux_sd
    assert "lm_head.qweight" in aux_sd

    packed_model = load_airbit_causal_lm(packed_dir, device="cpu", dtype="float32", packed=True)
    assert isinstance(packed_model.model.embed_tokens, QuantizedEmbedding)
    assert isinstance(packed_model.lm_head, QuantizedLMHead)
    assert packed_model.model.embed_tokens.embed_scale is None
    assert packed_model.lm_head.qweight is not packed_model.model.embed_tokens.qweight

    bench = evaluate_causal_lm(packed_model, tokens[:2], device=torch.device("cpu"), gen_tokens=5)
    assert 0 < bench.perplexity < 1e6
    assert bench.decode_tok_per_sec > 0

    with torch.no_grad():
        gen_out = packed_model.generate(input_ids=tokens[:1, :6], max_new_tokens=4, do_sample=False)
    assert gen_out.shape == (1, 10)

    # Verify hash of frozen aux_weights between stage3a and stage4 is identical
    h_src = hashlib.sha256((stage3a_dir / "aux_weights.safetensors").read_bytes()).hexdigest()
    h_dst = hashlib.sha256((stage4_dir / "aux_weights.safetensors").read_bytes()).hexdigest()
    assert h_src == h_dst
