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


def test_blockwise_distillation_rollback_guard_and_scale_clamp(tmp_path) -> None:
    """Stage 3a clamps GroupQuantLinear.scales >= 1e-6 and rolls back if loss worsens or goes non-finite."""
    import json

    from safetensors.torch import load_file
    from transformers import Gemma2Config, Gemma2ForCausalLM

    from airbit.core.config import CompressionConfig, DistillConfig
    from airbit.io.model_io import stream_convert_model
    from airbit.train.blockwise import run_blockwise_distillation

    torch.manual_seed(91)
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

    stage2_dir = tmp_path / "stage2_hybrid"
    stream_convert_model(
        CompressionConfig(
            model_id=str(teacher_dir),
            output_dir=str(stage2_dir),
            quant_preset="hybrid_3gb",
            group_size=32,
            device="cpu",
            storage_dtype="float32",
        )
    )
    tokens = torch.randint(1, 120, (4, 16))

    # 1. Destabilizing LR must trigger the rollback guard so Stage 3a never degrades a block
    out_explode = tmp_path / "distill_explode"
    run_blockwise_distillation(
        DistillConfig(
            teacher_model_id=str(teacher_dir),
            student_dir=str(stage2_dir),
            output_dir=str(out_explode),
            num_samples=4,
            seq_len=16,
            batch_size=2,
            epochs_per_block=2,
            lr=5.0,
            device="cpu",
            dtype="float32",
        ),
        token_sequences=tokens,
    )
    explode_metrics = json.loads((out_explode / "airbit_manifest.json").read_text())["distill_metrics"]
    for layer_idx in range(2):
        m = explode_metrics[str(layer_idx)]
        assert m["rolled_back"] is True
        assert m["loss_after"] == pytest.approx(m["loss_before"], abs=1e-5)

        src_sd = load_file(str(stage2_dir / "layers" / f"layer_{layer_idx:04d}.safetensors"))
        dst_sd = load_file(str(out_explode / "layers" / f"layer_{layer_idx:04d}.safetensors"))
        for k, v in src_sd.items():
            assert torch.equal(v, dst_sd[k]), f"Layer {layer_idx} key {k} was not rolled back cleanly"
            if k.endswith(".scales"):
                assert torch.isfinite(dst_sd[k]).all()
                assert (dst_sd[k] >= torch.tensor(1e-6, dtype=dst_sd[k].dtype)).all()

    # 2. Reasonable LR must never degrade loss and must keep all GroupQuant scales >= 1e-6
    out_ok = tmp_path / "distill_ok"
    run_blockwise_distillation(
        DistillConfig(
            teacher_model_id=str(teacher_dir),
            student_dir=str(stage2_dir),
            output_dir=str(out_ok),
            num_samples=4,
            seq_len=16,
            batch_size=2,
            epochs_per_block=2,
            lr=1e-3,
            device="cpu",
            dtype="float32",
        ),
        token_sequences=tokens,
    )
    ok_metrics = json.loads((out_ok / "airbit_manifest.json").read_text())["distill_metrics"]
    for layer_idx in range(2):
        m = ok_metrics[str(layer_idx)]
        assert m["loss_after"] <= m["loss_before"] + 1e-5
        dst_sd = load_file(str(out_ok / "layers" / f"layer_{layer_idx:04d}.safetensors"))
        for k, v in dst_sd.items():
            if k.endswith(".scales"):
                assert torch.isfinite(v).all()
                assert (v >= torch.tensor(1e-6, dtype=v.dtype)).all()
