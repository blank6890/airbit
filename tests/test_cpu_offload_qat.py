"""Tests for Phase 4c: Layer-wise CPU-Offloaded Optimizer QAT (CPUOffloadAdamW)."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from transformers import Gemma2Config, Gemma2ForCausalLM

from airbit.core.config import CompressionConfig, QATConfig
from airbit.core.hardware import HardwareProfile, estimate_job_budget
from airbit.io.logit_cache import extract_teacher_logits_streaming
from airbit.io.model_io import load_airbit_causal_lm, pack_airbit_checkpoint, stream_convert_model
from airbit.quant.littlebit_linear import LittleBitLinear
from airbit.train.cpu_offload_optim import CPUOffloadAdamW
from airbit.train.qat_trainer import run_offline_qat


def test_cpu_offload_adamw_exact_equivalence_and_immediate_grad_free() -> None:
    torch.manual_seed(7)
    base_linear = nn.Linear(64, 48, bias=True)
    lb_ref, _ = LittleBitLinear.from_linear(base_linear, rank=16, itq_iters=10, storage_dtype=torch.float32)
    lb_off, _ = LittleBitLinear.from_linear(base_linear, rank=16, itq_iters=10, storage_dtype=torch.float32)
    lb_off.load_state_dict(lb_ref.state_dict())

    opt_ref = torch.optim.AdamW(lb_ref.parameters(), lr=3e-3, weight_decay=0.01)
    opt_off = CPUOffloadAdamW(
        lb_off.parameters(),
        lr=3e-3,
        weight_decay=0.01,
        immediate_grad_offload=True,
        pin_memory=False,
    )

    try:
        for step in range(4):
            opt_ref.zero_grad(set_to_none=True)
            opt_off.zero_grad(set_to_none=True)

            # 2 micro-batches of gradient accumulation
            for micro in range(2):
                torch.manual_seed(100 + step * 10 + micro)
                x = torch.randn(2, 4, 64)
                target = torch.randn(2, 4, 48)

                loss_ref = ((lb_ref(x) - target) ** 2).mean() / 2.0
                loss_ref.backward()

                loss_off = ((lb_off(x) - target) ** 2).mean() / 2.0
                loss_off.backward()

                # Immediate grad offload clears param.grad immediately during backward
                for p in lb_off.parameters():
                    assert p.grad is None

            torch.nn.utils.clip_grad_norm_(lb_ref.parameters(), 1.0)
            opt_off.clip_grad_norm_(1.0)
            opt_ref.step()
            opt_off.step()

        for (n1, p1), (n2, p2) in zip(lb_ref.named_parameters(), lb_off.named_parameters()):
            assert n1 == n2
            assert torch.allclose(p1, p2, atol=1e-6), f"Mismatch in {n1}"

        stats = opt_off.offload_stats()
        assert stats["gpu_optimizer_state_mb"] == 0.0
        assert stats["offloaded_state_mb"] > 0.0
        assert stats["step"] == 4

        # Verify state_dict / load_state_dict round-trip
        saved_sd = opt_off.state_dict()
        opt_off2 = CPUOffloadAdamW(lb_off.parameters(), lr=3e-3, weight_decay=0.01)
        try:
            opt_off2.load_state_dict(saved_sd)
            assert opt_off2.offload_stats()["step"] == 4
        finally:
            opt_off2.close()
    finally:
        opt_off.close()
        assert len(opt_off._hooks) == 0


def test_gemma2_offline_qat_with_cpu_offload_optimizer(tmp_path: Path) -> None:
    torch.manual_seed(55)
    teacher_dir = tmp_path / "teacher"
    cfg = Gemma2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=32,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    Gemma2ForCausalLM(cfg).save_pretrained(str(teacher_dir), safe_serialization=True)

    stage2_dir = tmp_path / "stage2"
    cache_dir = tmp_path / "cache"
    qat_dir = tmp_path / "qat_offload"
    packed_dir = tmp_path / "packed"

    stream_convert_model(
        CompressionConfig(
            model_id=str(teacher_dir),
            output_dir=str(stage2_dir),
            target_bpw=0.6,
            itq_iters=10,
            svid_iters=2,
            align_rank_to=16,
            min_rank=16,
            device="cpu",
            storage_dtype="float32",
        )
    )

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
    )

    summary = run_offline_qat(
        QATConfig(
            student_dir=str(stage2_dir),
            logit_cache_dir=str(cache_dir),
            output_dir=str(qat_dir),
            max_steps=3,
            lr=5e-3,
            batch_size=2,
            grad_accum_steps=1,
            chunk_size=8,
            gradient_checkpointing=False,
            cpu_offload_optimizer=True,
            device="cpu",
            dtype="float32",
        )
    )
    assert summary["steps"] == 3
    assert summary["optimizer"] == "cpu_offload_adamw"
    assert summary["cpu_offload_stats"]["gpu_optimizer_state_mb"] == 0.0
    assert summary["cpu_offload_stats"]["offloaded_state_mb"] > 0.0

    pack_stats = pack_airbit_checkpoint(qat_dir, packed_dir)
    assert pack_stats["packed_layers"] == 2
    packed_model = load_airbit_causal_lm(packed_dir, device="cpu", dtype="float32", packed=True)
    with torch.no_grad():
        out = packed_model(input_ids=tokens[:1])
    assert out.logits.shape == (1, 16, 128)


def test_budget_estimator_recommends_cpu_offload_on_16gb_gpu() -> None:
    hw_16gb = HardwareProfile(
        os_name="Linux",
        cpu_model="Test CPU",
        cpu_cores_logical=16,
        cpu_cores_physical=8,
        simd_flags=["avx2"],
        ram_total_gb=128.0,
        ram_available_gb=100.0,
        disk_free_gb=500.0,
        cuda_available=True,
        cuda_device_name="NVIDIA T4 16GB",
        cuda_vram_total_gb=16.0,
        mps_available=False,
        recommended_device="cuda",
        recommended_dtype="float16",
    )
    budget = estimate_job_budget(hw_16gb, params_billions=9.0, num_layers=42, target_bpw=0.5)
    assert budget.stage4_qat_cpu_offload_gpu_mem_gb < budget.stage4_qat_full_gpu_mem_gb
    assert budget.stage4_qat_cpu_offload_gpu_mem_gb <= 16.0
    assert "CPU-Offloaded" in budget.recommended_qat_strategy


def test_qat_config_kd_tail_bucket_selects_the_kd_loss(tmp_path: Path) -> None:
    torch.manual_seed(56)
    teacher_dir = tmp_path / "teacher"
    cfg = Gemma2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=32,
        max_position_embeddings=64, tie_word_embeddings=True,
    )
    Gemma2ForCausalLM(cfg).save_pretrained(str(teacher_dir), safe_serialization=True)
    stage2_dir, cache_dir = tmp_path / "stage2", tmp_path / "cache"
    stream_convert_model(
        CompressionConfig(
            model_id=str(teacher_dir), output_dir=str(stage2_dir), target_bpw=0.6, itq_iters=5,
            svid_iters=1, align_rank_to=16, min_rank=16, device="cpu", storage_dtype="float32",
        )
    )
    extract_teacher_logits_streaming(
        teacher_model_id=str(teacher_dir), token_sequences=torch.randint(1, 120, (2, 16)),
        cache_dir=cache_dir, top_k=8, shard_size=2, micro_batch_size=2, device="cpu", dtype="float32",
    )

    def initial_kd_loss(tail_bucket: bool) -> float:
        summary = run_offline_qat(
            QATConfig(
                student_dir=str(stage2_dir), logit_cache_dir=str(cache_dir),
                output_dir=str(tmp_path / f"qat_{tail_bucket}"), max_steps=1, batch_size=2,
                grad_accum_steps=1, kl_weight=1.0, ce_weight=0.0, gradient_checkpointing=False,
                kd_tail_bucket=tail_bucket, device="cpu", dtype="float32",
            )
        )
        return summary["initial_loss"]

    assert initial_kd_loss(True) != pytest.approx(initial_kd_loss(False), rel=1e-3)
