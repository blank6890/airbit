"""Tests for streaming imatrix collection, activation-weighted SVD/ITQ, and LittleBit LoRA residual."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from transformers import Gemma2Config, Gemma2ForCausalLM, LlamaConfig, LlamaForCausalLM

from airbit.quant.imatrix import collect_imatrix_streaming, load_layer_imatrix
from airbit.quant.littlebit_linear import LittleBitLinear, replace_linears_in_module
from airbit.quant.svd_itq import initialize_littlebit_weights

TARGET_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def _reference_full_model_imatrix(
    model: nn.Module,
    tokens: torch.Tensor,
) -> dict[int, dict[str, torch.Tensor]]:
    """Compute exact per-layer per-projection E[x^2] via forward pre-hooks on the full model."""
    layers = model.model.layers
    sum_sq: dict[tuple[int, str], torch.Tensor] = {}
    counts: dict[tuple[int, str], int] = {}
    handles = []

    for layer_idx, layer in enumerate(layers):
        for suffix in TARGET_SUFFIXES:
            cur = layer
            for part in suffix.split("."):
                cur = getattr(cur, part)
            assert isinstance(cur, nn.Linear)
            key = (layer_idx, suffix)
            sum_sq[key] = torch.zeros(cur.in_features, dtype=torch.float64)
            counts[key] = 0

            def _make_hook(k: tuple[int, str]):
                def _hook(_m, inputs):
                    x2d = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).to(torch.float64)
                    sum_sq[k].add_((x2d * x2d).sum(dim=0))
                    counts[k] += int(x2d.shape[0])

                return _hook

            handles.append(cur.register_forward_pre_hook(_make_hook(key)))

    try:
        with torch.no_grad():
            model(input_ids=tokens, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    out: dict[int, dict[str, torch.Tensor]] = {}
    for (layer_idx, suffix), acc in sum_sq.items():
        out.setdefault(layer_idx, {})[suffix] = (acc / counts[(layer_idx, suffix)]).to(torch.float32)
    return out


def test_collect_imatrix_streaming_matches_reference_gemma2(tmp_path: Path) -> None:
    torch.manual_seed(17)
    cfg = Gemma2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=10,  # Intentionally < seq_len=16 to exercise sliding-window attention parity too
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    model = Gemma2ForCausalLM(cfg).eval()
    teacher_dir = tmp_path / "tiny_gemma2"
    model.save_pretrained(str(teacher_dir), safe_serialization=True)

    tokens = torch.randint(0, 128, (6, 16), dtype=torch.long)
    ref = _reference_full_model_imatrix(model, tokens)

    out_dir = tmp_path / "imatrix_dir"
    callback_calls: list[tuple[int, int]] = []
    summary = collect_imatrix_streaming(
        model_id=str(teacher_dir),
        token_sequences=tokens,
        out_path=out_dir,
        batch_size=2,
        device="cpu",
        dtype="float32",
        on_layer_done=lambda idx, total, _m: callback_calls.append((idx, total)),
    )

    assert (out_dir / "imatrix.safetensors").exists()
    assert (out_dir / "imatrix_meta.json").exists()
    assert callback_calls == [(0, 2), (1, 2)]
    assert summary["num_layers"] == 2
    assert summary["num_tokens"] == 6 * 16
    assert summary["num_tensors"] == 2 * len(TARGET_SUFFIXES)

    meta = json.loads((out_dir / "imatrix_meta.json").read_text(encoding="utf-8"))
    assert meta["num_tokens"] == 96

    for layer_idx in range(2):
        loaded = load_layer_imatrix(out_dir, layer_idx=layer_idx, device="cpu")
        assert set(loaded.keys()) == set(TARGET_SUFFIXES)
        for suffix in TARGET_SUFFIXES:
            got = loaded[suffix]
            expected = ref[layer_idx][suffix]
            assert got.dtype == torch.float32
            assert got.shape == expected.shape
            assert torch.allclose(got, expected, rtol=1e-4, atol=1e-5), (
                f"Mismatch on Gemma2 layer {layer_idx}.{suffix}: "
                f"max_diff={(got - expected).abs().max().item()}"
            )


def test_collect_imatrix_streaming_matches_reference_llama_file_path(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg).eval()
    teacher_dir = tmp_path / "tiny_llama"
    model.save_pretrained(str(teacher_dir), safe_serialization=True)

    tokens = torch.randint(0, 96, (5, 12), dtype=torch.long)
    ref = _reference_full_model_imatrix(model, tokens)

    out_file = tmp_path / "custom_imatrix.safetensors"
    summary = collect_imatrix_streaming(
        model_id=str(teacher_dir),
        token_sequences=tokens,
        out_path=out_file,
        batch_size=2,
        device="cpu",
        dtype="float32",
    )

    assert out_file.exists()
    assert out_file.with_suffix(".meta.json").exists()
    assert summary["num_tokens"] == 5 * 12

    for layer_idx in range(2):
        loaded = load_layer_imatrix(out_file, layer_idx=layer_idx, device="cpu")
        assert set(loaded.keys()) == set(TARGET_SUFFIXES)
        for suffix in TARGET_SUFFIXES:
            got = loaded[suffix]
            expected = ref[layer_idx][suffix]
            assert got.dtype == torch.float32
            assert torch.allclose(got, expected, rtol=1e-4, atol=1e-5), (
                f"Mismatch on Llama layer {layer_idx}.{suffix}: "
                f"max_diff={(got - expected).abs().max().item()}"
            )


def test_activation_weighted_svd_reduces_activation_error_on_skewed_channels() -> None:
    torch.manual_seed(7)
    in_features, out_features = 128, 96
    rank = 16

    linear = nn.Linear(in_features, out_features, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.randn(out_features, in_features) * 0.5)

    # Skewed input distribution: 12 salient channels with ~40x higher amplitude than remaining channels
    channel_std = torch.full((in_features,), 0.15)
    channel_std[:12] = 6.0
    x = torch.randn(512, in_features) * channel_std.unsqueeze(0)
    act_importance = (x * x).mean(dim=0)

    lb_unweighted, _ = LittleBitLinear.from_linear(
        linear,
        rank=rank,
        use_itq=True,
        itq_iters=25,
        svid_iters=3,
        storage_dtype=torch.float32,
        seed=42,
        act_importance=None,
    )
    lb_weighted, _ = LittleBitLinear.from_linear(
        linear,
        rank=rank,
        use_itq=True,
        itq_iters=25,
        svid_iters=3,
        storage_dtype=torch.float32,
        seed=42,
        act_importance=act_importance,
    )

    with torch.no_grad():
        y_ref = linear(x)
        err_unweighted = (y_ref - lb_unweighted(x)).pow(2).sum(dim=-1).mean().item()
        err_weighted = (y_ref - lb_weighted(x)).pow(2).sum(dim=-1).mean().item()

    assert err_weighted < err_unweighted * 0.5, (
        f"Expected weighted SVD error ({err_weighted:.4f}) to be significantly smaller than "
        f"unweighted error ({err_unweighted:.4f})"
    )


def test_weighted_svd_edge_cases_and_replace_linears_in_module() -> None:
    torch.manual_seed(11)
    w = torch.randn(64, 48)

    # Zero importance vector should remain finite (clamped cleanly)
    res_zero = initialize_littlebit_weights(
        w,
        rank=16,
        use_itq=True,
        itq_iters=10,
        svid_iters=2,
        act_importance=torch.zeros(48),
    )
    assert torch.isfinite(res_zero.s_v_row).all()
    assert torch.isfinite(res_zero.s_u_row).all()
    assert torch.isfinite(res_zero.s_lat).all()

    # Wrong importance shape should raise ValueError
    with pytest.raises(ValueError, match="act_importance"):
        initialize_littlebit_weights(w, rank=16, act_importance=torch.ones(32))

    # replace_linears_in_module threads layer_imatrix properly
    block = nn.Module()
    block.proj = nn.Linear(48, 64, bias=True)
    layer_imatrix = {"proj": torch.linspace(0.1, 10.0, 48)}
    stats = replace_linears_in_module(
        block,
        target_suffixes=("proj",),
        target_bpw=0.6,
        itq_iters=10,
        svid_iters=2,
        align_rank_to=16,
        min_rank=16,
        storage_dtype=torch.float32,
        layer_imatrix=layer_imatrix,
    )
    assert "proj" in stats
    assert isinstance(block.proj, LittleBitLinear)


@pytest.mark.parametrize("use_bias", [False, True])
def test_littlebit_attach_lora_preserves_output_gradients_and_packed_parity(use_bias: bool) -> None:
    torch.manual_seed(23)
    orig = nn.Linear(96, 64, bias=use_bias)
    lb, _ = LittleBitLinear.from_linear(
        orig,
        rank=24,
        use_itq=True,
        itq_iters=15,
        storage_dtype=torch.float32,
    )

    x = torch.randn(2, 6, 96)
    with torch.no_grad():
        y_before_lora = lb(x)

    # Attach LoRA: lora_b is zero-initialized so initial output must be identically preserved
    ret = lb.attach_lora(rank=8, alpha=16.0)
    assert ret is lb
    assert lb.lora_rank == 8
    assert lb.lora_alpha == 16.0
    assert lb.lora_a is not None and lb.lora_a.shape == (8, 96)
    assert lb.lora_b is not None and lb.lora_b.shape == (64, 8)
    assert lb.lora_a.abs().sum() > 0
    assert lb.lora_b.abs().sum() == 0

    with torch.no_grad():
        y_after_lora = lb(x)
    assert torch.allclose(y_before_lora, y_after_lora, atol=0.0, rtol=0.0)

    # Verify gradients flow through LoRA parameters in QAT mode
    x_grad = x.clone().requires_grad_(True)
    loss = lb(x_grad).pow(2).mean()
    loss.backward()
    assert lb.lora_b.grad is not None and lb.lora_b.grad.abs().sum() > 0
    # Simulate one optimizer step so lora_b becomes non-zero and lora_a also receives gradients
    with torch.no_grad():
        lb.lora_b.sub_(0.1 * lb.lora_b.grad)
    lb.zero_grad()
    lb(x).pow(2).mean().backward()
    assert lb.lora_a.grad is not None and lb.lora_a.grad.abs().sum() > 0
    assert lb.lora_b.grad is not None and lb.lora_b.grad.abs().sum() > 0

    # Verify non-zero LoRA actually changes output and maintains exact QAT <-> Packed parity
    with torch.no_grad():
        y_qat_with_lora = lb(x)
        assert not torch.allclose(y_qat_with_lora, y_before_lora, atol=1e-4)

        lb.pack()
        assert lb.is_packed
        assert lb.u_latent is None and lb.v_latent is None
        assert lb.lora_a is not None and lb.lora_b is not None
        assert lb.lora_rank == 8

        y_packed_with_lora = lb(x)
        assert torch.allclose(y_qat_with_lora, y_packed_with_lora, atol=1e-5)

    # Verify gradients also flow into LoRA params in packed mode even when x.requires_grad is False
    lb.zero_grad()
    lb(x).pow(2).mean().backward()
    assert lb.lora_a.grad is not None and lb.lora_a.grad.abs().sum() > 0
    assert lb.lora_b.grad is not None and lb.lora_b.grad.abs().sum() > 0

    # Unpack back to QAT and verify LoRA params + numerical parity are preserved
    with torch.no_grad():
        lb.unpack_to_qat(dtype=torch.float32)
        assert not lb.is_packed
        assert lb.lora_a is not None and lb.lora_b is not None
        y_unpacked = lb(x)
        assert torch.allclose(y_qat_with_lora, y_unpacked, atol=1e-5)
