"""Tests for the Stage 3a block-wise activation distillation loss."""

import pytest
import torch

from airbit.train.blockwise import _activation_distill_loss


def _block_io(residual_scale: float):
    torch.manual_seed(0)
    x = torch.randn(2, 8, 32) * residual_scale  # residual stream entering the block
    teacher_delta = torch.randn(2, 8, 32)  # what the teacher block adds
    return x, teacher_delta


def test_delta_loss_ignores_residual_stream_magnitude() -> None:
    losses = []
    for scale in (1.0, 1000.0):
        x, d = _block_io(scale)
        student_delta = 0.5 * d + 0.3 * torch.randn_like(d)
        losses.append(
            _activation_distill_loss(x + student_delta, x + d, cosine_weight=0.1, block_input=x).item()
        )

    assert losses[0] == pytest.approx(losses[1], rel=1e-3)


def test_delta_loss_hand_derived_values_for_perfect_and_reversed_student() -> None:
    x, d = _block_io(100.0)

    perfect = _activation_distill_loss(x + d, x + d, cosine_weight=0.1, block_input=x)
    reversed_ = _activation_distill_loss(x - d, x + d, cosine_weight=0.1, block_input=x)

    # rel_mse = mean((2d)^2) / mean(d^2) = 4 ; cosine distance of -d vs d = 2 ; 4 + 0.1 * 2
    assert perfect.item() == pytest.approx(0.0, abs=1e-5)
    assert reversed_.item() == pytest.approx(4.2, rel=1e-3)



def test_distill_config_loss_on_block_delta_selects_the_block_loss(tmp_path) -> None:
    from transformers import Gemma2Config, Gemma2ForCausalLM

    from airbit.core.config import CompressionConfig, DistillConfig
    from airbit.io.model_io import stream_convert_model
    from airbit.train.blockwise import run_blockwise_distillation

    torch.manual_seed(57)
    teacher_dir = tmp_path / "teacher"
    cfg = Gemma2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=32,
        max_position_embeddings=64, tie_word_embeddings=True,
    )
    Gemma2ForCausalLM(cfg).save_pretrained(str(teacher_dir), safe_serialization=True)
    stage2_dir = tmp_path / "stage2"
    stream_convert_model(
        CompressionConfig(
            model_id=str(teacher_dir), output_dir=str(stage2_dir), target_bpw=0.6, itq_iters=5,
            svid_iters=1, align_rank_to=16, min_rank=16, device="cpu", storage_dtype="float32",
        )
    )
    tokens = torch.randint(1, 120, (2, 16))

    def layer0_loss_before(on_delta: bool) -> float:
        out = tmp_path / f"distill_{on_delta}"
        run_blockwise_distillation(
            DistillConfig(
                teacher_model_id=str(teacher_dir), student_dir=str(stage2_dir), output_dir=str(out),
                num_samples=2, seq_len=16, batch_size=2, epochs_per_block=1,
                loss_on_block_delta=on_delta, device="cpu", dtype="float32",
            ),
            token_sequences=tokens,
        )
        import json

        return json.loads((out / "airbit_manifest.json").read_text())["distill_metrics"]["0"]["loss_before"]

    assert layer0_loss_before(True) != pytest.approx(layer0_loss_before(False), rel=1e-2)
