"""Tests for upgraded Stage 4 QAT features: freeze_embeddings, cosine LR, tau annealing, scales & LoRA modes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import Gemma2Config, Gemma2ForCausalLM

from airbit.core.config import CompressionConfig, QATConfig
from airbit.io.logit_cache import extract_teacher_logits_streaming
from airbit.io.model_io import load_airbit_causal_lm, pack_airbit_checkpoint, stream_convert_model
from airbit.quant.group_quant import GroupQuantLinear
from airbit.quant.littlebit_linear import LittleBitLinear
from airbit.train.qat_trainer import (
    _configure_qat_trainability,
    _prepare_amp_fp16_trainable_params,
    _restore_amp_fp16_param_dtypes,
    run_offline_qat,
)


def _setup_hybrid_student_and_cache(tmp_path: Path) -> tuple[Path, Path, torch.Tensor]:
    """Create a tiny 3-layer Gemma2 student with `hybrid_compact` (both GroupQuant and LittleBit) + logit cache."""
    torch.manual_seed(77)
    teacher_dir = tmp_path / "teacher"
    cfg = Gemma2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=32,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    Gemma2ForCausalLM(cfg).save_pretrained(str(teacher_dir), safe_serialization=True)

    student_dir = tmp_path / "student"
    cache_dir = tmp_path / "cache"

    stream_convert_model(
        CompressionConfig(
            model_id=str(teacher_dir),
            output_dir=str(student_dir),
            target_bpw=0.5,
            quant_preset="hybrid_compact",
            group_size=32,
            itq_iters=10,
            svid_iters=2,
            align_rank_to=16,
            min_rank=16,
            device="cpu",
            storage_dtype="float32",
        )
    )

    torch.manual_seed(88)
    tokens = torch.randint(1, 120, (4, 16), dtype=torch.long)
    extract_teacher_logits_streaming(
        teacher_model_id=str(teacher_dir),
        token_sequences=tokens,
        cache_dir=cache_dir,
        top_k=16,
        shard_size=4,
        micro_batch_size=2,
        device="cpu",
        dtype="float32",
        logit_chunk_size=8,
    )
    return student_dir, cache_dir, tokens


def test_freeze_embeddings_and_grad_checkpointing(tmp_path: Path) -> None:
    """freeze_embeddings=True copies aux_weights byte-identically and keeps gradients flowing under grad_ckpt."""
    student_dir, cache_dir, _ = _setup_hybrid_student_and_cache(tmp_path)
    src_aux_bytes = (student_dir / "aux_weights.safetensors").read_bytes()
    src_aux_sha = hashlib.sha256(src_aux_bytes).hexdigest()

    # Frozen embeddings + gradient checkpointing enabled
    out_frozen = tmp_path / "qat_frozen"
    summary_frozen = run_offline_qat(
        QATConfig(
            student_dir=str(student_dir),
            logit_cache_dir=str(cache_dir),
            output_dir=str(out_frozen),
            max_steps=4,
            lr=5e-3,
            batch_size=2,
            grad_accum_steps=1,
            chunk_size=8,
            freeze_embeddings=True,
            gradient_checkpointing=True,
            device="cpu",
            dtype="float32",
        )
    )
    assert summary_frozen["steps"] == 4
    assert summary_frozen["freeze_embeddings"] is True
    assert hashlib.sha256((out_frozen / "aux_weights.safetensors").read_bytes()).hexdigest() == src_aux_sha

    # Verify transformer layer weights DID move (gradients flowed through gradient checkpointing!)
    src_l1 = load_file(str(student_dir / "layers" / "layer_0001.safetensors"))
    dst_l1 = load_file(str(out_frozen / "layers" / "layer_0001.safetensors"))
    assert not torch.equal(src_l1["mlp.gate_proj.s_lat"], dst_l1["mlp.gate_proj.s_lat"])

    # Unfrozen embeddings: embed_tokens.weight should change
    out_unfrozen = tmp_path / "qat_unfrozen"
    summary_unfrozen = run_offline_qat(
        QATConfig(
            student_dir=str(student_dir),
            logit_cache_dir=str(cache_dir),
            output_dir=str(out_unfrozen),
            max_steps=3,
            lr=5e-3,
            batch_size=2,
            grad_accum_steps=1,
            chunk_size=8,
            freeze_embeddings=False,
            gradient_checkpointing=False,
            device="cpu",
            dtype="float32",
        )
    )
    assert summary_unfrozen["trainable_params"] > summary_frozen["trainable_params"]
    src_aux = load_file(str(student_dir / "aux_weights.safetensors"))
    dst_aux = load_file(str(out_unfrozen / "aux_weights.safetensors"))
    assert not torch.equal(src_aux["model.embed_tokens.weight"], dst_aux["model.embed_tokens.weight"])


def test_cosine_lr_schedule_and_smooth_tau_annealing(tmp_path: Path) -> None:
    """Verify linear warmup + cosine LR decay, constant LR, and linear smooth_tau annealing."""
    student_dir, cache_dir, _ = _setup_hybrid_student_and_cache(tmp_path)

    cosine_records: list[dict[str, float]] = []
    run_offline_qat(
        QATConfig(
            student_dir=str(student_dir),
            logit_cache_dir=str(cache_dir),
            output_dir=str(tmp_path / "qat_cosine"),
            max_steps=10,
            lr=1e-2,
            batch_size=2,
            grad_accum_steps=1,
            chunk_size=8,
            lr_schedule="cosine",
            warmup_ratio=0.2,
            min_lr_ratio=0.1,
            tau_start=1.0,
            tau_end=4.0,
            gradient_checkpointing=False,
            device="cpu",
            dtype="float32",
        ),
        on_step_done=lambda _step, stats: cosine_records.append(dict(stats)),
    )

    assert len(cosine_records) == 10
    lrs = [r["lr"] for r in cosine_records]
    taus = [r["smooth_tau"] for r in cosine_records]

    # Warmup: step 1 at 0.5x lr, step 2 reaches peak lr
    assert lrs[0] == pytest.approx(5e-3, rel=1e-4)
    assert lrs[1] == pytest.approx(1e-2, rel=1e-4)
    # Cosine decay after warmup: monotonically non-increasing and ends near min_lr_ratio * lr
    for i in range(2, len(lrs) - 1):
        assert lrs[i] >= lrs[i + 1]
    assert lrs[-1] < lrs[1] * 0.3
    assert lrs[-1] >= 1e-2 * 0.1 - 1e-6

    # SmoothSign tau linearly anneals from tau_start=1.0 to tau_end=4.0
    assert taus[0] == pytest.approx(1.0, abs=1e-4)
    assert taus[-1] == pytest.approx(4.0, abs=1e-4)
    for i in range(len(taus) - 1):
        assert taus[i + 1] > taus[i]

    # Constant LR check
    const_records: list[dict[str, float]] = []
    run_offline_qat(
        QATConfig(
            student_dir=str(student_dir),
            logit_cache_dir=str(cache_dir),
            output_dir=str(tmp_path / "qat_const"),
            max_steps=4,
            lr=2e-3,
            batch_size=2,
            grad_accum_steps=1,
            chunk_size=8,
            lr_schedule="constant",
            gradient_checkpointing=False,
            device="cpu",
            dtype="float32",
        ),
        on_step_done=lambda _step, stats: const_records.append(dict(stats)),
    )
    assert all(r["lr"] == pytest.approx(2e-3, rel=1e-6) for r in const_records)


def test_train_mode_scales_freezes_base_weights_and_reduces_loss(tmp_path: Path) -> None:
    """train_mode='scales' keeps u_latent, v_latent, and GroupQuant weight unchanged while reducing loss."""
    student_dir, cache_dir, _ = _setup_hybrid_student_and_cache(tmp_path)
    out_dir = tmp_path / "qat_scales"

    losses: list[float] = []
    summary = run_offline_qat(
        QATConfig(
            student_dir=str(student_dir),
            logit_cache_dir=str(cache_dir),
            output_dir=str(out_dir),
            max_steps=12,
            lr=2e-2,
            batch_size=4,
            grad_accum_steps=1,
            chunk_size=8,
            train_mode="scales",
            freeze_embeddings=True,
            gradient_checkpointing=False,
            device="cpu",
            dtype="float32",
        ),
        on_step_done=lambda _step, stats: losses.append(stats["loss"]),
    )
    assert summary["train_mode"] == "scales"
    assert losses[-1] < losses[0], f"Expected loss drop in scales mode, got {losses[0]} -> {losses[-1]}"

    # Layer 0 (GroupQuantLinear): base `weight` unchanged, `scales`/`zeros` updated
    src_l0 = load_file(str(student_dir / "layers" / "layer_0000.safetensors"))
    dst_l0 = load_file(str(out_dir / "layers" / "layer_0000.safetensors"))
    assert torch.equal(src_l0["self_attn.q_proj.weight"], dst_l0["self_attn.q_proj.weight"])
    assert not torch.equal(src_l0["self_attn.q_proj.scales"], dst_l0["self_attn.q_proj.scales"])

    # Layer 1 (mixed GroupQuant attention + LittleBit MLP): base weights unchanged, scales updated
    src_l1 = load_file(str(student_dir / "layers" / "layer_0001.safetensors"))
    dst_l1 = load_file(str(out_dir / "layers" / "layer_0001.safetensors"))
    assert torch.equal(src_l1["self_attn.q_proj.weight"], dst_l1["self_attn.q_proj.weight"])
    assert torch.equal(src_l1["mlp.gate_proj.u_latent"], dst_l1["mlp.gate_proj.u_latent"])
    assert torch.equal(src_l1["mlp.gate_proj.v_latent"], dst_l1["mlp.gate_proj.v_latent"])
    assert not torch.equal(src_l1["mlp.gate_proj.s_lat"], dst_l1["mlp.gate_proj.s_lat"])


def test_train_mode_lora_persists_manifest_and_pack_load_parity(tmp_path: Path) -> None:
    """train_mode='lora' attaches LoRA, freezes base weights, records lora_rank in manifest, and keeps QAT<->Packed parity."""
    student_dir, cache_dir, tokens = _setup_hybrid_student_and_cache(tmp_path)
    qat_dir = tmp_path / "qat_lora"
    packed_dir = tmp_path / "packed_lora"

    losses: list[float] = []
    summary = run_offline_qat(
        QATConfig(
            student_dir=str(student_dir),
            logit_cache_dir=str(cache_dir),
            output_dir=str(qat_dir),
            max_steps=10,
            lr=2e-2,
            batch_size=4,
            grad_accum_steps=1,
            chunk_size=8,
            train_mode="lora",
            lora_rank=4,
            freeze_embeddings=True,
            gradient_checkpointing=False,
            device="cpu",
            dtype="float32",
        ),
        on_step_done=lambda _step, stats: losses.append(stats["loss"]),
    )
    assert summary["train_mode"] == "lora"
    assert losses[-1] < losses[0]

    # Verify manifest recorded lora_rank=4 across all layers & projections
    manifest = json.loads((qat_dir / "airbit_manifest.json").read_text(encoding="utf-8"))
    assert manifest["lora_rank"] == 4
    for layer_specs in manifest["layer_specs"].values():
        for spec in layer_specs.values():
            assert spec["lora_rank"] == 4

    # Verify base weights AND GroupQuant scales/zeros remained frozen while LittleBit scales & LoRA updated
    src_l0 = load_file(str(student_dir / "layers" / "layer_0000.safetensors"))
    dst_l0 = load_file(str(qat_dir / "layers" / "layer_0000.safetensors"))
    assert torch.equal(src_l0["self_attn.q_proj.weight"], dst_l0["self_attn.q_proj.weight"])
    assert torch.equal(src_l0["self_attn.q_proj.scales"], dst_l0["self_attn.q_proj.scales"])
    assert torch.equal(src_l0["self_attn.q_proj.zeros"], dst_l0["self_attn.q_proj.zeros"])

    src_l1 = load_file(str(student_dir / "layers" / "layer_0001.safetensors"))
    dst_l1 = load_file(str(qat_dir / "layers" / "layer_0001.safetensors"))
    assert torch.equal(src_l1["self_attn.q_proj.weight"], dst_l1["self_attn.q_proj.weight"])
    assert torch.equal(src_l1["self_attn.q_proj.scales"], dst_l1["self_attn.q_proj.scales"])
    assert torch.equal(src_l1["self_attn.q_proj.zeros"], dst_l1["self_attn.q_proj.zeros"])
    assert torch.equal(src_l1["mlp.gate_proj.u_latent"], dst_l1["mlp.gate_proj.u_latent"])
    assert torch.equal(src_l1["mlp.gate_proj.v_latent"], dst_l1["mlp.gate_proj.v_latent"])
    assert not torch.equal(src_l1["mlp.gate_proj.s_lat"], dst_l1["mlp.gate_proj.s_lat"])
    assert dst_l1["self_attn.q_proj.lora_a"].shape[0] == 4
    assert dst_l1["mlp.gate_proj.lora_a"].shape[0] == 4
    assert dst_l1["self_attn.q_proj.lora_b"].abs().sum().item() > 0
    assert dst_l1["mlp.gate_proj.lora_b"].abs().sum().item() > 0

    # Pack with FP16/BF16 aux (embed_bits=16) and verify exact QAT <-> Packed parity
    pack_stats = pack_airbit_checkpoint(qat_dir, packed_dir, embed_bits=16)
    assert pack_stats["packed_layers"] == 3

    # Compare packed model loaded from QAT dir vs packed dir (exact fp32 parity via QAT->packed)
    qat_model = load_airbit_causal_lm(qat_dir, device="cpu", dtype="float32", packed=False)
    qat_as_packed = load_airbit_causal_lm(qat_dir, device="cpu", dtype="float32", packed=True)
    disk_packed = load_airbit_causal_lm(packed_dir, device="cpu", dtype="float32", packed=True)

    # Confirm LoRA survived pack + reload on both GroupQuantLinear and LittleBitLinear
    l1_attn = disk_packed.model.layers[1].self_attn.q_proj
    l1_mlp = disk_packed.model.layers[1].mlp.gate_proj
    assert isinstance(l1_attn, GroupQuantLinear) and l1_attn.is_packed and l1_attn.lora_rank == 4
    assert isinstance(l1_mlp, LittleBitLinear) and l1_mlp.is_packed and l1_mlp.lora_rank == 4

    probe = tokens[:1, :8]
    with torch.no_grad():
        out_qat = qat_model(input_ids=probe).logits
        out_qat_packed = qat_as_packed(input_ids=probe).logits
        out_disk_packed = disk_packed(input_ids=probe).logits

    # Exact float32 QAT <-> Packed parity (atol=1e-5)
    assert torch.allclose(out_qat, out_qat_packed, atol=1e-5)
    # Disk-packed stores bfloat16 scales/lora so stays closely aligned with float32 QAT
    assert torch.allclose(out_qat, out_disk_packed, atol=5e-2)


def test_amp_fp16_promotes_only_trainable_params_and_restores_dtype(tmp_path: Path) -> None:
    """AMP FP16 preparation promotes only trainable params to FP32 so GradScaler.unscale_ never sees FP16 grads."""
    student_dir, cache_dir, _ = _setup_hybrid_student_and_cache(tmp_path)
    manifest = json.loads((student_dir / "airbit_manifest.json").read_text(encoding="utf-8"))

    # Load student directly in torch.float16 (bypassing CPU string->bf16 fallback) and configure scales mode
    model = load_airbit_causal_lm(student_dir, device="cpu", dtype=torch.float16, packed=False)
    cfg = QATConfig(
        student_dir=str(student_dir),
        logit_cache_dir=str(cache_dir),
        output_dir=str(tmp_path / "qat_amp"),
        max_steps=2,
        train_mode="scales",
        freeze_embeddings=True,
        use_amp_fp16=True,
        gradient_checkpointing=False,
        device="cpu",
        dtype="float16",
    )
    _configure_qat_trainability(model, cfg, manifest)

    promoted = _prepare_amp_fp16_trainable_params(model)
    assert len(promoted) > 0

    # Every trainable parameter must be FP32 (preventing ValueError: Attempting to unscale FP16 gradients)
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.dtype == torch.float32, f"Trainable param {name} should be FP32, got {p.dtype}"
        else:
            assert p.dtype == torch.float16, f"Frozen param {name} should stay FP16, got {p.dtype}"

    # Frozen aux weights and frozen base weights stay FP16
    assert model.model.embed_tokens.weight.dtype == torch.float16
    assert model.lm_head.weight.dtype == torch.float16
    assert model.model.norm.weight.dtype == torch.float16
    assert model.model.layers[0].self_attn.q_proj.weight.dtype == torch.float16
    assert model.model.layers[1].mlp.gate_proj.u_latent.dtype == torch.float16
    assert model.model.layers[1].mlp.gate_proj.v_latent.dtype == torch.float16
    # Trainable scales are FP32
    assert model.model.layers[0].self_attn.q_proj.scales.dtype == torch.float32
    assert model.model.layers[1].mlp.gate_proj.s_lat.dtype == torch.float32

    # Restoring casts promoted trainable parameters cleanly back to FP16 for checkpoint saving
    _restore_amp_fp16_param_dtypes(promoted)
    for name, p in model.named_parameters():
        assert p.dtype == torch.float16, f"Param {name} should be restored to FP16, got {p.dtype}"

    # If CUDA is available on this host, execute a real FP16 AMP + GradScaler step end-to-end
    if torch.cuda.is_available():
        cuda_out = tmp_path / "qat_cuda_amp"
        cuda_summary = run_offline_qat(
            QATConfig(
                student_dir=str(student_dir),
                logit_cache_dir=str(cache_dir),
                output_dir=str(cuda_out),
                max_steps=2,
                lr=5e-3,
                batch_size=2,
                grad_accum_steps=1,
                chunk_size=8,
                train_mode="scales",
                freeze_embeddings=True,
                use_amp_fp16=True,
                gradient_checkpointing=False,
                device="cuda",
                dtype="float16",
            )
        )
        assert cuda_summary["steps"] == 2
        assert cuda_summary["use_grad_scaler"] is True
        saved_l1 = load_file(str(cuda_out / "layers" / "layer_0001.safetensors"))
        assert saved_l1["mlp.gate_proj.s_lat"].dtype == torch.float16


def test_train_mode_lora_freezes_group_quant_scales_and_zeros(tmp_path: Path) -> None:
    """train_mode='lora' freezes GroupQuantLinear scales/zeros (classic QLoRA) while training LoRA & LittleBit scales."""
    student_dir, cache_dir, _ = _setup_hybrid_student_and_cache(tmp_path)
    manifest = json.loads((student_dir / "airbit_manifest.json").read_text(encoding="utf-8"))

    model = load_airbit_causal_lm(student_dir, device="cpu", dtype=torch.float16, packed=False)
    cfg = QATConfig(
        student_dir=str(student_dir),
        logit_cache_dir=str(cache_dir),
        output_dir=str(tmp_path / "qat_lora_cfg"),
        max_steps=2,
        train_mode="lora",
        lora_rank=4,
        freeze_embeddings=True,
        use_amp_fp16=True,
        gradient_checkpointing=False,
        device="cpu",
        dtype="float16",
    )
    _configure_qat_trainability(model, cfg, manifest)

    gq_count = 0
    lb_count = 0
    for mod in model.modules():
        if isinstance(mod, GroupQuantLinear):
            gq_count += 1
            assert mod.weight is not None and not mod.weight.requires_grad
            assert not mod.scales.requires_grad
            assert not mod.zeros.requires_grad
            assert mod.lora_a is not None and mod.lora_a.requires_grad
            assert mod.lora_b is not None and mod.lora_b.requires_grad
        elif isinstance(mod, LittleBitLinear):
            lb_count += 1
            assert mod.u_latent is not None and not mod.u_latent.requires_grad
            assert mod.v_latent is not None and not mod.v_latent.requires_grad
            assert mod.s_u_row.requires_grad
            assert mod.s_v_row.requires_grad
            assert mod.s_lat.requires_grad
            assert mod.lora_a is not None and mod.lora_a.requires_grad
            assert mod.lora_b is not None and mod.lora_b.requires_grad
    assert gq_count > 0 and lb_count > 0

    # Under AMP FP16 promotion, frozen GroupQuant scales/zeros stay FP16 while LoRA params promote to FP32
    promoted = _prepare_amp_fp16_trainable_params(model)
    assert len(promoted) > 0
    for mod in model.modules():
        if isinstance(mod, GroupQuantLinear):
            assert mod.scales.dtype == torch.float16
            assert mod.zeros.dtype == torch.float16
            assert mod.lora_a is not None and mod.lora_a.dtype == torch.float32
            assert mod.lora_b is not None and mod.lora_b.dtype == torch.float32
    _restore_amp_fp16_param_dtypes(promoted)


def test_qat_clamps_group_quant_scales_after_optimizer_step(tmp_path: Path) -> None:
    """run_offline_qat clamps GroupQuantLinear.scales >= 1e-6 after every optimizer step even at aggressive LR."""
    student_dir, cache_dir, _ = _setup_hybrid_student_and_cache(tmp_path)
    out_dir = tmp_path / "qat_aggressive_scales"

    summary = run_offline_qat(
        QATConfig(
            student_dir=str(student_dir),
            logit_cache_dir=str(cache_dir),
            output_dir=str(out_dir),
            max_steps=6,
            lr=0.5,
            batch_size=2,
            grad_accum_steps=1,
            chunk_size=8,
            train_mode="scales",
            freeze_embeddings=True,
            gradient_checkpointing=False,
            device="cpu",
            dtype="float32",
        )
    )
    assert summary["steps"] == 6
    for layer_file in sorted((out_dir / "layers").glob("layer_*.safetensors")):
        sd = load_file(str(layer_file))
        for k, v in sd.items():
            if k.endswith(".scales"):
                assert torch.isfinite(v).all(), f"Non-finite scale in {layer_file.name}:{k}"
                assert (v >= torch.tensor(1e-6, dtype=v.dtype)).all(), (
                    f"Scale below 1e-6 in {layer_file.name}:{k}"
                )

