"""Unit tests for INT4 / INT8 quantized embeddings, chunked LM head, and aux state dict helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

import airbit.quant.aux_quant as aux_quant
from airbit.quant.aux_quant import (
    QuantizedEmbedding,
    QuantizedLMHead,
    deduplicate_state_dict,
    pack_int4_grouped,
    pack_int8_per_row,
    quantize_aux_state_dict,
    unpack_int4_grouped,
    unpack_int8_per_row,
)


def _rel_mse(orig: torch.Tensor, recon: torch.Tensor) -> float:
    diff = orig.float() - recon.float()
    return float((diff.pow(2).sum() / orig.float().pow(2).sum().clamp_min(1e-12)).item())


class TestInt4Primitives:
    @pytest.mark.parametrize(
        ("rows", "in_features", "group_size"),
        [
            (64, 128, 64),
            (32, 256, 32),
            (17, 70, 64),  # non-multiple of group_size, even
            (19, 67, 64),  # non-multiple of group_size, odd
            (13, 1, 64),  # single column
            (11, 37, 15),  # odd group_size, non-multiple
        ],
    )
    @pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_int4_roundtrip_accuracy_and_shapes(
        self,
        rows: int,
        in_features: int,
        group_size: int,
        out_dtype: torch.dtype,
    ) -> None:
        torch.manual_seed(0)
        w = torch.randn(rows, in_features, dtype=torch.float32) * 0.05 + 0.01

        qw, scales, zeros = pack_int4_grouped(w, group_size=group_size)
        assert qw.dtype == torch.uint8
        assert scales.dtype == torch.float16
        assert zeros.dtype == torch.float16
        assert qw.shape == (rows, (in_features + 1) // 2)
        assert scales.shape == (rows, math.ceil(in_features / group_size))
        assert zeros.shape == scales.shape

        recon = unpack_int4_grouped(
            qw, scales, zeros, in_features=in_features, group_size=group_size, dtype=out_dtype
        )
        assert recon.shape == (rows, in_features)
        assert recon.dtype == out_dtype
        # Asymmetric 4-bit quantization of Gaussian weights has ~0.004-0.01 relative MSE
        assert _rel_mse(w, recon) < 0.02

    def test_int4_nibble_layout_low_even_high_odd(self) -> None:
        # Values 0..15 exact integer grid -> scale=1.0, zero=0.0, q = [0, 1, ..., 15]
        row = torch.arange(16, dtype=torch.float32).unsqueeze(0)
        qw, scales, zeros = pack_int4_grouped(row, group_size=16)
        assert qw.shape == (1, 8)
        assert scales.item() == pytest.approx(1.0)
        assert zeros.item() == pytest.approx(0.0)

        for byte_idx in range(8):
            byte_val = int(qw[0, byte_idx].item())
            low = byte_val & 0x0F
            high = (byte_val >> 4) & 0x0F
            assert low == 2 * byte_idx
            assert high == 2 * byte_idx + 1

        recon = unpack_int4_grouped(qw, scales, zeros, in_features=16, group_size=16, dtype=torch.float32)
        assert torch.allclose(recon, row, atol=1e-6)

    def test_int4_zero_constant_and_empty_rows(self) -> None:
        w = torch.zeros(4, 70, dtype=torch.float32)
        w[1].fill_(3.25)
        w[2].fill_(-2.5)
        w[3] = torch.linspace(-1.0, 1.0, 70)

        qw, scales, zeros = pack_int4_grouped(w, group_size=64)
        recon = unpack_int4_grouped(qw, scales, zeros, in_features=70, group_size=64, dtype=torch.float32)
        assert torch.isfinite(recon).all()
        assert torch.all(recon[0] == 0.0)
        assert torch.allclose(recon[1], torch.full((70,), 3.25), atol=1e-3)
        assert torch.allclose(recon[2], torch.full((70,), -2.5), atol=1e-3)

        empty = torch.empty((0, 70), dtype=torch.float32)
        eqw, esc, ezr = pack_int4_grouped(empty, group_size=64)
        assert eqw.shape == (0, 35)
        assert esc.shape == (0, 2)
        erecon = unpack_int4_grouped(eqw, esc, ezr, in_features=70, group_size=64, dtype=torch.float16)
        assert erecon.shape == (0, 70)

    def test_int4_partial_group_does_not_distort_range(self) -> None:
        # Tail 6 elements are all near +10.0; zero-padding would collapse dynamic range to [0, 10.1]
        w = torch.zeros(1, 70, dtype=torch.float32)
        w[0, :64] = torch.linspace(-1.0, 1.0, 64)
        w[0, 64:] = torch.tensor([10.0, 10.02, 10.04, 10.06, 10.08, 10.10])

        qw, scales, zeros = pack_int4_grouped(w, group_size=64)
        recon = unpack_int4_grouped(qw, scales, zeros, in_features=70, group_size=64, dtype=torch.float32)
        max_tail_err = (recon[0, 64:] - w[0, 64:]).abs().max().item()
        assert max_tail_err < 0.02


class TestInt8Primitives:
    @pytest.mark.parametrize(("rows", "in_features"), [(64, 128), (19, 67), (8, 1)])
    @pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.float32])
    def test_int8_roundtrip_accuracy(self, rows: int, in_features: int, out_dtype: torch.dtype) -> None:
        torch.manual_seed(1)
        w = torch.randn(rows, in_features, dtype=torch.float32) * 0.1
        qw, scales = pack_int8_per_row(w)
        assert qw.dtype == torch.int8
        assert scales.dtype == torch.float16
        assert qw.shape == (rows, in_features)
        assert scales.shape == (rows,)
        assert int(qw.min().item()) >= -127
        assert int(qw.max().item()) <= 127

        recon = unpack_int8_per_row(qw, scales, dtype=out_dtype)
        assert recon.shape == (rows, in_features)
        assert recon.dtype == out_dtype
        assert _rel_mse(w, recon) < 1e-3

        # Also accepts (rows, 1) scales
        recon_2d = unpack_int8_per_row(qw, scales.unsqueeze(-1), dtype=out_dtype)
        assert torch.equal(recon, recon_2d)

    def test_int8_zero_and_empty_rows(self) -> None:
        w = torch.zeros(3, 33, dtype=torch.float32)
        w[1] = torch.linspace(-0.5, 0.5, 33)
        qw, scales = pack_int8_per_row(w)
        recon = unpack_int8_per_row(qw, scales, dtype=torch.float32)
        assert torch.isfinite(recon).all()
        assert torch.all(recon[0] == 0.0)
        assert torch.all(recon[2] == 0.0)

        eqw, esc = pack_int8_per_row(torch.empty((0, 33), dtype=torch.float32))
        assert eqw.shape == (0, 33)
        assert esc.shape == (0,)
        assert unpack_int8_per_row(eqw, esc, dtype=torch.float16).shape == (0, 33)


class TestQuantizedEmbedding:
    @pytest.mark.parametrize("bits", [4, 8])
    @pytest.mark.parametrize("embedding_dim", [64, 70, 128])
    def test_exact_row_lookup_vs_full_table(self, bits: int, embedding_dim: int) -> None:
        torch.manual_seed(42)
        vocab_size = 256
        embed = nn.Embedding(vocab_size, embedding_dim)
        q_embed = QuantizedEmbedding.from_embedding(embed, bits=bits, group_size=64)

        assert q_embed.qweight.dtype == (torch.uint8 if bits == 4 else torch.int8)
        assert q_embed.scales.dtype == torch.float16
        assert (q_embed.zeros is not None and q_embed.zeros.dtype == torch.float16) if bits == 4 else (
            q_embed.zeros is None
        )

        # Dequantize full table explicitly for reference
        if bits == 4:
            full_table = unpack_int4_grouped(
                q_embed.qweight,
                q_embed.scales,
                q_embed.zeros,
                in_features=embedding_dim,
                group_size=64,
                dtype=q_embed.compute_dtype,
            )
        else:
            full_table = unpack_int8_per_row(q_embed.qweight, q_embed.scales, dtype=q_embed.compute_dtype)

        for shape in [(7,), (3, 11), (2, 4, 5), (2, 0)]:
            ids = torch.randint(0, vocab_size, shape, dtype=torch.long)
            out = q_embed(ids)
            ref = full_table[ids]
            assert out.shape == (*shape, embedding_dim)
            assert out.dtype == ref.dtype
            assert torch.equal(out, ref)

    @pytest.mark.parametrize("bits", [4, 8])
    def test_forward_never_expands_full_vocab_table(self, bits: int, monkeypatch: pytest.MonkeyPatch) -> None:
        torch.manual_seed(7)
        vocab_size, hidden = 1024, 128
        q_embed = QuantizedEmbedding.from_weight(torch.randn(vocab_size, hidden), bits=bits, group_size=64)
        ids = torch.tensor([[1, 5, 9], [2, 100, 500]], dtype=torch.long)

        seen_shapes: list[tuple[int, ...]] = []
        if bits == 4:
            orig_fn = aux_quant.unpack_int4_grouped

            def spy(qweight, *args, **kwargs):
                seen_shapes.append(tuple(qweight.shape))
                return orig_fn(qweight, *args, **kwargs)

            monkeypatch.setattr(aux_quant, "unpack_int4_grouped", spy)
        else:
            orig_fn = aux_quant.unpack_int8_per_row

            def spy(qweight, *args, **kwargs):
                seen_shapes.append(tuple(qweight.shape))
                return orig_fn(qweight, *args, **kwargs)

            monkeypatch.setattr(aux_quant, "unpack_int8_per_row", spy)

        out = q_embed(ids)
        assert out.shape == (2, 3, hidden)
        assert len(seen_shapes) == 1
        assert seen_shapes[0][:-1] == (2, 3)
        assert seen_shapes[0][0] != vocab_size

    @pytest.mark.parametrize("bits", [4, 8])
    def test_padding_idx_and_gemma_embed_scale(self, bits: int) -> None:
        torch.manual_seed(3)
        w = torch.randn(32, 64, dtype=torch.float32)
        q_embed = QuantizedEmbedding.from_weight(w, bits=bits, group_size=32, padding_idx=0)
        ids = torch.tensor([[0, 5, 0, 12]], dtype=torch.long)
        out = q_embed(ids)
        assert torch.all(out[0, 0] == 0.0)
        assert torch.all(out[0, 2] == 0.0)
        assert out[0, 1].abs().sum() > 0

        # Negative padding_idx works like nn.Embedding
        q_neg = QuantizedEmbedding.from_weight(w, bits=bits, group_size=32, padding_idx=-1)
        assert q_neg.padding_idx == 31
        assert torch.all(q_neg(torch.tensor([31])) == 0.0)

        # Gemma-style scaled embedding attribute is preserved by from_embedding
        class _ScaledEmbed(nn.Embedding):
            def __init__(self, v: int, h: int) -> None:
                super().__init__(v, h)
                self.embed_scale = math.sqrt(h)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return super().forward(x) * self.embed_scale

        scaled = _ScaledEmbed(32, 64)
        q_scaled = QuantizedEmbedding.from_embedding(scaled, bits=bits, group_size=32)
        assert q_scaled.embed_scale == pytest.approx(8.0)
        ids = torch.tensor([1, 2, 3])
        assert _rel_mse(scaled(ids), q_scaled(ids)) < 0.02

    def test_int4_size_reduction_over_3x(self) -> None:
        vocab_size, hidden = 2048, 512
        w_fp16 = torch.randn(vocab_size, hidden, dtype=torch.float16)
        fp16_bytes = w_fp16.numel() * w_fp16.element_size()

        q_embed = QuantizedEmbedding.from_weight(w_fp16, bits=4, group_size=64)
        ratio = fp16_bytes / q_embed.storage_bytes
        assert ratio > 3.0


class TestQuantizedLMHead:
    @pytest.mark.parametrize("bits", [4, 8])
    @pytest.mark.parametrize("use_bias", [False, True])
    @pytest.mark.parametrize("chunk_vocab", [37, 64, 300])
    @pytest.mark.parametrize("in_features", [64, 70])
    def test_chunked_projection_parity_vs_full_matmul(
        self,
        bits: int,
        use_bias: bool,
        chunk_vocab: int,
        in_features: int,
    ) -> None:
        torch.manual_seed(11)
        out_features = 257  # intentionally non-multiple of chunk_vocab
        linear = nn.Linear(in_features, out_features, bias=use_bias)
        q_head = QuantizedLMHead.from_linear(linear, bits=bits, group_size=64, chunk_vocab=chunk_vocab)

        if bits == 4:
            full_w = unpack_int4_grouped(
                q_head.qweight,
                q_head.scales,
                q_head.zeros,
                in_features=in_features,
                group_size=64,
                dtype=torch.float32,
            )
        else:
            full_w = unpack_int8_per_row(q_head.qweight, q_head.scales, dtype=torch.float32)

        x = torch.randn(2, 5, in_features, dtype=torch.float32)
        y_chunked = q_head(x)
        y_ref = F.linear(x, full_w, q_head.bias)
        assert y_chunked.shape == (2, 5, out_features)
        assert torch.allclose(y_chunked, y_ref, atol=1e-5, rtol=1e-5)

        # Also check quantization quality relative to original FP32 linear
        y_orig = linear(x)
        assert _rel_mse(y_orig, y_chunked) < (0.02 if bits == 4 else 1e-3)

        # Empty sequence length works cleanly
        x_empty = torch.empty((2, 0, in_features), dtype=torch.float32)
        assert q_head(x_empty).shape == (2, 0, out_features)

    def test_chunked_projection_bounds_chunk_rows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        torch.manual_seed(9)
        q_head = QuantizedLMHead.from_weight(torch.randn(200, 64), bits=4, group_size=64, chunk_vocab=48)
        chunk_sizes: list[int] = []
        orig_chunk = q_head._dequant_chunk

        def spy(start: int, end: int, dtype: torch.dtype) -> torch.Tensor:
            chunk_sizes.append(end - start)
            return orig_chunk(start, end, dtype)

        monkeypatch.setattr(q_head, "_dequant_chunk", spy)
        out = q_head(torch.randn(1, 4, 64))
        assert out.shape == (1, 4, 200)
        assert chunk_sizes == [48, 48, 48, 48, 8]
        assert max(chunk_sizes) <= 48

    @pytest.mark.parametrize("bits", [4, 8])
    def test_tie_to_embedding_and_safetensors_dedup(self, bits: int, tmp_path: Path) -> None:
        torch.manual_seed(5)
        vocab, hidden = 128, 64

        class _ToyLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = QuantizedEmbedding.from_weight(
                    torch.randn(vocab, hidden, dtype=torch.float16), bits=bits, group_size=32
                )
                self.lm_head = QuantizedLMHead(hidden, vocab, bits=bits, group_size=32, chunk_vocab=50)
                self.lm_head.tie_to_embedding(self.embed)

        toy = _ToyLM()
        # Exact object identity & shared storage pointers
        assert toy.lm_head.qweight is toy.embed.qweight
        assert toy.lm_head.scales is toy.embed.scales
        assert toy.lm_head.zeros is toy.embed.zeros
        assert toy.lm_head.qweight.data_ptr() == toy.embed.qweight.data_ptr()
        assert toy.lm_head.scales.data_ptr() == toy.embed.scales.data_ptr()

        # Raw state_dict has shared memory -> safetensors rejects it without deduplication
        raw_sd = toy.state_dict()
        with pytest.raises(RuntimeError):
            save_file(raw_sd, str(tmp_path / "should_fail.safetensors"))

        # Deduplicated state_dict saves cleanly and stores vocab only once
        dedup_sd = deduplicate_state_dict(raw_sd)
        assert not any(k.startswith("lm_head.") for k in dedup_sd)
        saved_path = tmp_path / f"tied_bits{bits}.safetensors"
        save_file(dedup_sd, str(saved_path))

        # Reload into fresh model + re-tie -> exact numerical parity
        reloaded = _ToyLM()
        loaded_sd = load_file(str(saved_path), device="cpu")
        reloaded.load_state_dict(loaded_sd, strict=False)
        reloaded.lm_head.tie_to_embedding(reloaded.embed)

        ids = torch.tensor([[1, 7, 42]])
        h = torch.randn(1, 3, hidden, dtype=torch.float16)
        assert torch.equal(toy.embed(ids), reloaded.embed(ids))
        assert torch.equal(toy.lm_head(h), reloaded.lm_head(h))

    def test_tie_to_embedding_validation_errors(self) -> None:
        q_emb = QuantizedEmbedding(128, 64, bits=4, group_size=64)
        with pytest.raises(ValueError):
            QuantizedLMHead(64, 256, bits=4, group_size=64).tie_to_embedding(q_emb)
        with pytest.raises(ValueError):
            QuantizedLMHead(64, 128, bits=8).tie_to_embedding(q_emb)
        with pytest.raises(ValueError):
            QuantizedLMHead(64, 128, bits=4, group_size=32).tie_to_embedding(q_emb)


class TestQuantizeAuxStateDict:
    @pytest.mark.parametrize("bits", [4, 8])
    def test_untied_aux_state_dict_and_reload(self, bits: int, tmp_path: Path) -> None:
        torch.manual_seed(17)
        vocab, hidden = 1024, 256
        aux_sd = {
            "model.embed_tokens.weight": torch.randn(vocab, hidden, dtype=torch.float16),
            "lm_head.weight": torch.randn(vocab, hidden, dtype=torch.float16),
            "lm_head.bias": torch.randn(vocab, dtype=torch.float16),
            "model.norm.weight": torch.ones(hidden, dtype=torch.float16),
        }

        new_sd, meta = quantize_aux_state_dict(
            aux_sd,
            embed_key="model.embed_tokens.weight",
            lm_head_key="lm_head.weight",
            bits=bits,
            group_size=64,
        )

        # Metadata is JSON-serializable and records required fields
        json.dumps(meta)
        assert meta["bits"] == bits
        assert meta["group_size"] == 64
        assert meta["embed_key"] == "model.embed_tokens.weight"
        assert meta["lm_head_key"] == "lm_head.weight"
        assert meta["tied"] is False
        assert meta["shapes"]["model.embed_tokens.weight"] == [vocab, hidden]
        assert meta["shapes"]["lm_head.weight"] == [vocab, hidden]
        assert meta["bytes_saved"] > 0
        if bits == 4:
            assert meta["compression_ratio"] > 3.0
        else:
            assert meta["compression_ratio"] > 1.9

        # Untouched aux tensors preserved
        assert torch.equal(new_sd["model.norm.weight"], aux_sd["model.norm.weight"])
        assert torch.equal(new_sd["lm_head.bias"], aux_sd["lm_head.bias"])
        assert "model.embed_tokens.weight" not in new_sd
        assert "lm_head.weight" not in new_sd
        assert "model.embed_tokens.qweight" in new_sd
        assert "lm_head.qweight" in new_sd
        assert ("model.embed_tokens.zeros" in new_sd) == (bits == 4)

        # Safetensors save & reload roundtrip
        sf_path = tmp_path / f"aux_untied_{bits}.safetensors"
        save_file(new_sd, str(sf_path))
        loaded = load_file(str(sf_path), device="cpu")

        q_embed = QuantizedEmbedding(vocab, hidden, bits=bits, group_size=64, compute_dtype=torch.float16)
        q_head = QuantizedLMHead(
            hidden, vocab, bits=bits, group_size=64, bias=True, chunk_vocab=128, compute_dtype=torch.float16
        )
        embed_sd = {k.removeprefix("model.embed_tokens."): v for k, v in loaded.items() if k.startswith("model.embed_tokens.")}
        head_sd = {k.removeprefix("lm_head."): v for k, v in loaded.items() if k.startswith("lm_head.")}
        q_embed.load_state_dict(embed_sd)
        q_head.load_state_dict(head_sd)

        ids = torch.tensor([[0, 17, 511]])
        emb_out = q_embed(ids)
        assert _rel_mse(aux_sd["model.embed_tokens.weight"][ids], emb_out) < (0.02 if bits == 4 else 1e-3)
        logits = q_head(emb_out)
        ref_logits = F.linear(emb_out, aux_sd["lm_head.weight"], aux_sd["lm_head.bias"])
        assert _rel_mse(ref_logits, logits) < (0.02 if bits == 4 else 1e-3)

    def test_tied_shared_storage_in_aux_sd(self, tmp_path: Path) -> None:
        torch.manual_seed(21)
        vocab, hidden = 1024, 256
        shared = torch.randn(vocab, hidden, dtype=torch.float16)
        aux_sd = {
            "language_model.model.embed_tokens.weight": shared,
            "language_model.lm_head.weight": shared,  # shares exact storage!
            "language_model.model.norm.weight": torch.ones(hidden, dtype=torch.float16),
        }

        new_sd, meta = quantize_aux_state_dict(
            aux_sd,
            embed_key="language_model.model.embed_tokens.weight",
            lm_head_key="language_model.lm_head.weight",
            bits=4,
            group_size=64,
        )
        assert meta["tied"] is True
        assert meta["compression_ratio"] > 3.0
        assert "language_model.model.embed_tokens.qweight" in new_sd
        assert "language_model.lm_head.qweight" not in new_sd
        assert "language_model.model.norm.weight" in new_sd

        # Saves directly to safetensors with zero shared-memory errors
        sf_path = tmp_path / "aux_tied_shared.safetensors"
        save_file(new_sd, str(sf_path))
        assert sf_path.stat().st_size < (shared.numel() * shared.element_size()) / 3.0

    def test_tied_omitted_lm_head_key(self, tmp_path: Path) -> None:
        torch.manual_seed(22)
        vocab, hidden = 512, 128
        aux_sd = {
            "model.embed_tokens.weight": torch.randn(vocab, hidden, dtype=torch.float16),
            "model.norm.weight": torch.ones(hidden, dtype=torch.float16),
        }
        new_sd, meta = quantize_aux_state_dict(
            aux_sd,
            embed_key="model.embed_tokens.weight",
            lm_head_key="lm_head.weight",
            bits=4,
            group_size=64,
        )
        assert meta["tied"] is True
        assert "lm_head.qweight" not in new_sd
        assert meta["compression_ratio"] > 3.0
        save_file(new_sd, str(tmp_path / "aux_tied_omitted.safetensors"))

    def test_missing_embed_key_raises(self) -> None:
        with pytest.raises(KeyError):
            quantize_aux_state_dict({}, embed_key="model.embed_tokens.weight")
