"""INT4 / INT8 quantized embeddings and LM head for low-VRAM auxiliary weight storage.

Embeddings and LM heads are never compressed to sub-1-bit (preserving AGENTS.md invariants);
instead they use group-wise asymmetric affine INT4 (2 nibbles/byte, FP16 scales & zeros) or
per-row symmetric INT8 (FP16 scales), cutting auxiliary checkpoint size by ~3.5x (INT4) or
~2x (INT8) while never expanding the full (vocab_size, hidden_size) table during inference.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_FP16_MAX = 65504.0


def pack_int4_grouped(
    weight: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a 2D weight matrix into group-wise asymmetric affine uint4 [0..15] bitstreams.

    Quantizes along the last dimension (`in_features`) in groups of `group_size`, packing two
    4-bit unsigned values per uint8 byte (low nibble = even index, high nibble = odd index).
    Non-multiple-of-`group_size` and odd `in_features` are padded cleanly without distorting
    the last partial group's dynamic range.

    Returns:
        `(qweight_uint8, scales_fp16, zeros_fp16)` with shapes:
          - `qweight_uint8`: `(rows, ceil(in_features / 2))`, `torch.uint8`
          - `scales_fp16`: `(rows, ceil(in_features / group_size))`, `torch.float16`
          - `zeros_fp16`: `(rows, ceil(in_features / group_size))`, `torch.float16`
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    rows, in_features = weight.shape
    if in_features <= 0:
        raise ValueError(f"in_features must be positive, got {in_features}")

    num_groups = math.ceil(in_features / group_size)
    packed_cols = (in_features + 1) // 2

    if rows == 0:
        return (
            torch.empty((0, packed_cols), dtype=torch.uint8, device=weight.device),
            torch.empty((0, num_groups), dtype=torch.float16, device=weight.device),
            torch.empty((0, num_groups), dtype=torch.float16, device=weight.device),
        )

    w = weight.detach().to(torch.float32)
    padded_in = num_groups * group_size
    pad_group = padded_in - in_features
    if pad_group > 0:
        # Replicate the last valid column (which belongs to the final group) so padding
        # lies inside [w_min, w_max] and never distorts the final group's quantization range.
        tail = w[:, -1:].expand(rows, pad_group)
        w_padded = torch.cat((w, tail), dim=-1)
    else:
        w_padded = w

    w_grouped = w_padded.view(rows, num_groups, group_size)
    w_min = w_grouped.amin(dim=-1)
    w_max = w_grouped.amax(dim=-1)

    zeros_fp16 = w_min.clamp(-_FP16_MAX, _FP16_MAX).to(torch.float16)
    scales_fp16 = ((w_max - w_min) / 15.0).clamp(0.0, _FP16_MAX).to(torch.float16)

    # Quantize against the exact FP16-rounded scales & zeros to minimize dequantization error.
    s_eff = scales_fp16.to(torch.float32)
    z_eff = zeros_fp16.to(torch.float32)
    safe_s = torch.where(s_eff > 0, s_eff, torch.ones_like(s_eff))

    q = torch.round((w_grouped - z_eff.unsqueeze(-1)) / safe_s.unsqueeze(-1)).clamp_(0.0, 15.0)
    q = torch.where(s_eff.unsqueeze(-1) > 0, q, torch.zeros_like(q))
    q_u8 = q.to(torch.uint8).reshape(rows, padded_in)[:, :in_features]

    if in_features % 2 == 1:
        q_u8 = F.pad(q_u8, (0, 1), value=0)

    low = q_u8[:, 0::2]
    high = q_u8[:, 1::2]
    qweight = (low | (high << 4)).contiguous()
    return qweight, scales_fp16.contiguous(), zeros_fp16.contiguous()


def unpack_int4_grouped(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    in_features: int,
    group_size: int = 64,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Dequantize packed uint4 weights back to floating point of shape `(*leading, in_features)`.

    Supports arbitrary leading dimensions (e.g. `(rows, ...)` or `(batch, seq, ...)`).
    """
    if qweight.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 qweight, got {qweight.dtype}")
    if qweight.ndim < 1:
        raise ValueError(f"Expected qweight with at least 1 dim, got shape {tuple(qweight.shape)}")
    if in_features <= 0:
        raise ValueError(f"in_features must be positive, got {in_features}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    leading = qweight.shape[:-1]
    packed_cols = qweight.shape[-1]
    expected_packed = (in_features + 1) // 2
    if packed_cols != expected_packed:
        raise ValueError(
            f"Expected qweight last dim {expected_packed} for in_features={in_features}, got {packed_cols}"
        )

    num_groups = math.ceil(in_features / group_size)
    if scales.shape != (*leading, num_groups) or zeros.shape != (*leading, num_groups):
        raise ValueError(
            f"Expected scales/zeros shape {(*leading, num_groups)}, "
            f"got {tuple(scales.shape)} and {tuple(zeros.shape)}"
        )

    low = qweight & 0x0F
    high = (qweight >> 4) & 0x0F
    unpacked = torch.stack((low, high), dim=-1).reshape(*leading, packed_cols * 2)
    if packed_cols * 2 > in_features:
        unpacked = unpacked[..., :in_features]

    padded_in = num_groups * group_size
    u_float = unpacked.to(dtype)
    if padded_in > in_features:
        u_float = F.pad(u_float, (0, padded_in - in_features), value=0.0)

    u_grouped = u_float.reshape(*leading, num_groups, group_size)
    s = scales.to(dtype).unsqueeze(-1)
    z = zeros.to(dtype).unsqueeze(-1)
    out = (u_grouped * s + z).reshape(*leading, padded_in)
    if padded_in > in_features:
        out = out[..., :in_features]
    return out


def pack_int8_per_row(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 2D weight matrix into symmetric per-row int8 [-127..127] with FP16 scales.

    Returns:
        `(qweight_int8, scales_fp16)` with shapes:
          - `qweight_int8`: `(rows, in_features)`, `torch.int8`
          - `scales_fp16`: `(rows,)`, `torch.float16`
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    rows, in_features = weight.shape
    if in_features <= 0:
        raise ValueError(f"in_features must be positive, got {in_features}")

    if rows == 0:
        return (
            torch.empty((0, in_features), dtype=torch.int8, device=weight.device),
            torch.empty((0,), dtype=torch.float16, device=weight.device),
        )

    w = weight.detach().to(torch.float32)
    abs_max = w.abs().amax(dim=-1)
    scales_fp16 = (abs_max / 127.0).clamp(0.0, _FP16_MAX).to(torch.float16)

    s_eff = scales_fp16.to(torch.float32)
    safe_s = torch.where(s_eff > 0, s_eff, torch.ones_like(s_eff))

    q = torch.round(w / safe_s.unsqueeze(-1)).clamp_(-127.0, 127.0)
    q = torch.where(s_eff.unsqueeze(-1) > 0, q, torch.zeros_like(q))
    return q.to(torch.int8).contiguous(), scales_fp16.contiguous()


def unpack_int8_per_row(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Dequantize symmetric per-row int8 weights back to floating point.

    Supports arbitrary leading dimensions and either `(*leading,)` or `(*leading, 1)` scales.
    """
    if qweight.dtype != torch.int8:
        raise ValueError(f"Expected int8 qweight, got {qweight.dtype}")
    if qweight.ndim < 1:
        raise ValueError(f"Expected qweight with at least 1 dim, got shape {tuple(qweight.shape)}")

    leading = qweight.shape[:-1]
    if scales.shape == leading:
        s = scales.to(dtype).unsqueeze(-1)
    elif scales.shape == (*leading, 1):
        s = scales.to(dtype)
    else:
        raise ValueError(
            f"Expected scales shape {leading} or {(*leading, 1)}, got {tuple(scales.shape)}"
        )
    return qweight.to(dtype) * s


class QuantizedEmbedding(nn.Module):
    """Drop-in quantized replacement for `nn.Embedding` using packed INT4 or INT8 storage.

    Gathers only the indexed rows (`qweight[input_ids]`) and dequantizes on-the-fly,
    never materializing the full `(num_embeddings, embedding_dim)` float table.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bits: int = 4,
        group_size: int = 64,
        padding_idx: int | None = None,
        compute_dtype: torch.dtype = torch.float16,
        embed_scale: float | None = None,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError(f"QuantizedEmbedding supports bits in (4, 8), got {bits}")
        if num_embeddings <= 0 or embedding_dim <= 0:
            raise ValueError(
                f"num_embeddings and embedding_dim must be positive, got ({num_embeddings}, {embedding_dim})"
            )
        if bits == 4 and group_size <= 0:
            raise ValueError(f"group_size must be positive for INT4, got {group_size}")

        if padding_idx is not None:
            if padding_idx < 0:
                padding_idx = num_embeddings + padding_idx
            if padding_idx < 0 or padding_idx >= num_embeddings:
                raise ValueError(
                    f"padding_idx must be within [-{num_embeddings}, {num_embeddings - 1}], got {padding_idx}"
                )

        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.padding_idx = padding_idx
        self.compute_dtype = compute_dtype
        self.embed_scale = float(embed_scale) if embed_scale is not None else None

        if self.bits == 4:
            packed_cols = (self.embedding_dim + 1) // 2
            num_groups = math.ceil(self.embedding_dim / self.group_size)
            self.register_buffer("qweight", torch.zeros((self.num_embeddings, packed_cols), dtype=torch.uint8))
            self.register_buffer("scales", torch.zeros((self.num_embeddings, num_groups), dtype=torch.float16))
            self.register_buffer("zeros", torch.zeros((self.num_embeddings, num_groups), dtype=torch.float16))
        else:
            self.register_buffer(
                "qweight", torch.zeros((self.num_embeddings, self.embedding_dim), dtype=torch.int8)
            )
            self.register_buffer("scales", torch.zeros((self.num_embeddings,), dtype=torch.float16))
            self.register_buffer("zeros", None)

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bits: int = 4,
        group_size: int = 64,
        padding_idx: int | None = None,
        compute_dtype: torch.dtype | None = None,
        embed_scale: float | None = None,
    ) -> QuantizedEmbedding:
        """Create a `QuantizedEmbedding` from a 2D weight tensor `(num_embeddings, embedding_dim)`."""
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D embedding weight, got shape {tuple(weight.shape)}")
        num_embeddings, embedding_dim = weight.shape
        dt = compute_dtype if compute_dtype is not None else (
            weight.dtype if weight.is_floating_point() else torch.float16
        )

        if bits == 4:
            qweight, scales, zeros = pack_int4_grouped(weight, group_size=group_size)
        elif bits == 8:
            qweight, scales = pack_int8_per_row(weight)
            zeros = None
        else:
            raise ValueError(f"QuantizedEmbedding supports bits in (4, 8), got {bits}")

        with torch.device("meta"):
            mod = cls(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                bits=bits,
                group_size=group_size,
                padding_idx=padding_idx,
                compute_dtype=dt,
                embed_scale=embed_scale,
            )
        mod.register_buffer("qweight", qweight)
        mod.register_buffer("scales", scales)
        mod.register_buffer("zeros", zeros)
        return mod

    @classmethod
    def from_embedding(
        cls,
        embed: nn.Embedding,
        bits: int = 4,
        group_size: int = 64,
        compute_dtype: torch.dtype | None = None,
    ) -> QuantizedEmbedding:
        """Convert an existing `nn.Embedding` (including Gemma scaled embeddings) to quantized form."""
        raw_scale = getattr(embed, "embed_scale", None)
        embed_scale: float | None = None
        if raw_scale is not None:
            embed_scale = float(raw_scale.item() if isinstance(raw_scale, torch.Tensor) else raw_scale)
        return cls.from_weight(
            embed.weight,
            bits=bits,
            group_size=group_size,
            padding_idx=embed.padding_idx,
            compute_dtype=compute_dtype,
            embed_scale=embed_scale,
        )

    @property
    def storage_bytes(self) -> int:
        total = self.qweight.numel() * self.qweight.element_size()
        total += self.scales.numel() * self.scales.element_size()
        if self.zeros is not None:
            total += self.zeros.numel() * self.zeros.element_size()
        return total

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        q = self.qweight[input_ids]
        s = self.scales[input_ids]
        if self.bits == 4:
            assert self.zeros is not None
            z = self.zeros[input_ids]
            out = unpack_int4_grouped(
                q,
                s,
                z,
                in_features=self.embedding_dim,
                group_size=self.group_size,
                dtype=self.compute_dtype,
            )
        else:
            out = unpack_int8_per_row(q, s, dtype=self.compute_dtype)

        if self.padding_idx is not None:
            out = out.masked_fill((input_ids == self.padding_idx).unsqueeze(-1), 0.0)
        if self.embed_scale is not None:
            out = out * self.embed_scale
        return out

    def extra_repr(self) -> str:
        s = f"{self.num_embeddings}, {self.embedding_dim}, bits={self.bits}"
        if self.bits == 4:
            s += f", group_size={self.group_size}"
        if self.padding_idx is not None:
            s += f", padding_idx={self.padding_idx}"
        if self.embed_scale is not None:
            s += f", embed_scale={self.embed_scale:.4g}"
        return s


class QuantizedLMHead(nn.Module):
    """Drop-in quantized replacement for `lm_head` (`nn.Linear`) with chunked vocab projection.

    Dequantizes at most `chunk_vocab` vocabulary rows at a time to keep peak memory small
    even on 152k-256k vocabularies, and supports zero-copy storage sharing with a tied
    `QuantizedEmbedding`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int = 4,
        group_size: int = 64,
        bias: bool = False,
        chunk_vocab: int = 8192,
        compute_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError(f"QuantizedLMHead supports bits in (4, 8), got {bits}")
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"in_features and out_features must be positive, got ({in_features}, {out_features})"
            )
        if bits == 4 and group_size <= 0:
            raise ValueError(f"group_size must be positive for INT4, got {group_size}")
        if chunk_vocab <= 0:
            raise ValueError(f"chunk_vocab must be positive, got {chunk_vocab}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.chunk_vocab = int(chunk_vocab)
        self.compute_dtype = compute_dtype

        if self.bits == 4:
            packed_cols = (self.in_features + 1) // 2
            num_groups = math.ceil(self.in_features / self.group_size)
            self.register_buffer("qweight", torch.zeros((self.out_features, packed_cols), dtype=torch.uint8))
            self.register_buffer("scales", torch.zeros((self.out_features, num_groups), dtype=torch.float16))
            self.register_buffer("zeros", torch.zeros((self.out_features, num_groups), dtype=torch.float16))
        else:
            self.register_buffer(
                "qweight", torch.zeros((self.out_features, self.in_features), dtype=torch.int8)
            )
            self.register_buffer("scales", torch.zeros((self.out_features,), dtype=torch.float16))
            self.register_buffer("zeros", None)

        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.out_features, dtype=compute_dtype)
            )
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bits: int = 4,
        group_size: int = 64,
        bias: torch.Tensor | None = None,
        chunk_vocab: int = 8192,
        compute_dtype: torch.dtype | None = None,
    ) -> QuantizedLMHead:
        """Create a `QuantizedLMHead` from a 2D weight tensor `(out_features, in_features)`."""
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
        out_features, in_features = weight.shape
        dt = compute_dtype if compute_dtype is not None else (
            weight.dtype if weight.is_floating_point() else torch.float16
        )

        if bits == 4:
            qweight, scales, zeros = pack_int4_grouped(weight, group_size=group_size)
        elif bits == 8:
            qweight, scales = pack_int8_per_row(weight)
            zeros = None
        else:
            raise ValueError(f"QuantizedLMHead supports bits in (4, 8), got {bits}")

        with torch.device("meta"):
            mod = cls(
                in_features=in_features,
                out_features=out_features,
                bits=bits,
                group_size=group_size,
                bias=bias is not None,
                chunk_vocab=chunk_vocab,
                compute_dtype=dt,
            )
        mod.register_buffer("qweight", qweight)
        mod.register_buffer("scales", scales)
        mod.register_buffer("zeros", zeros)
        if bias is not None:
            if bias.shape != (out_features,):
                raise ValueError(f"Expected bias shape ({out_features},), got {tuple(bias.shape)}")
            mod.bias = nn.Parameter(bias.detach().to(device=weight.device, dtype=dt).clone())
        return mod

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: int = 4,
        group_size: int = 64,
        chunk_vocab: int = 8192,
        compute_dtype: torch.dtype | None = None,
    ) -> QuantizedLMHead:
        """Convert an existing `nn.Linear` LM head to quantized form."""
        return cls.from_weight(
            linear.weight,
            bits=bits,
            group_size=group_size,
            bias=linear.bias,
            chunk_vocab=chunk_vocab,
            compute_dtype=compute_dtype,
        )

    def tie_to_embedding(self, q_embed: QuantizedEmbedding) -> None:
        """Share the exact `qweight`, `scales`, and `zeros` tensor objects with `q_embed`."""
        if q_embed.num_embeddings != self.out_features or q_embed.embedding_dim != self.in_features:
            raise ValueError(
                f"Cannot tie QuantizedLMHead({self.in_features}->{self.out_features}) to "
                f"QuantizedEmbedding({q_embed.num_embeddings}, {q_embed.embedding_dim})"
            )
        if q_embed.bits != self.bits:
            raise ValueError(
                f"Bit-width mismatch when tying: lm_head bits={self.bits}, embed bits={q_embed.bits}"
            )
        if self.bits == 4 and q_embed.group_size != self.group_size:
            raise ValueError(
                f"group_size mismatch when tying: lm_head={self.group_size}, embed={q_embed.group_size}"
            )

        self._buffers["qweight"] = q_embed.qweight
        self._buffers["scales"] = q_embed.scales
        self._buffers["zeros"] = q_embed.zeros

    @property
    def storage_bytes(self) -> int:
        total = self.qweight.numel() * self.qweight.element_size()
        total += self.scales.numel() * self.scales.element_size()
        if self.zeros is not None:
            total += self.zeros.numel() * self.zeros.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total

    def _dequant_chunk(self, start: int, end: int, dtype: torch.dtype) -> torch.Tensor:
        if self.bits == 4:
            assert self.zeros is not None
            return unpack_int4_grouped(
                self.qweight[start:end],
                self.scales[start:end],
                self.zeros[start:end],
                in_features=self.in_features,
                group_size=self.group_size,
                dtype=dtype,
            )
        return unpack_int8_per_row(self.qweight[start:end], self.scales[start:end], dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected hidden_states last dim {self.in_features}, got {hidden_states.shape[-1]}"
            )
        work_dtype = hidden_states.dtype if hidden_states.is_floating_point() else self.compute_dtype
        x = hidden_states if hidden_states.dtype == work_dtype else hidden_states.to(dtype=work_dtype)

        if self.chunk_vocab >= self.out_features:
            w = self._dequant_chunk(0, self.out_features, dtype=work_dtype)
            b = self.bias.to(dtype=work_dtype) if self.bias is not None else None
            return F.linear(x, w, b)

        chunks: list[torch.Tensor] = []
        for c0 in range(0, self.out_features, self.chunk_vocab):
            c1 = min(c0 + self.chunk_vocab, self.out_features)
            w_chunk = self._dequant_chunk(c0, c1, dtype=work_dtype)
            b_chunk = self.bias[c0:c1].to(dtype=work_dtype) if self.bias is not None else None
            chunks.append(F.linear(x, w_chunk, b_chunk))
        return torch.cat(chunks, dim=-1)

    def extra_repr(self) -> str:
        s = (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, chunk_vocab={self.chunk_vocab}, bias={self.bias is not None}"
        )
        if self.bits == 4:
            s += f", group_size={self.group_size}"
        return s


def _tensor_storage_key(t: torch.Tensor) -> tuple[int, int, tuple[int, ...], torch.dtype]:
    return (
        t.untyped_storage().data_ptr(),
        t.storage_offset(),
        tuple(t.shape),
        t.dtype,
    )


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.shape != b.shape or a.dtype != b.dtype:
        return False
    return (
        a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
        and a.storage_offset() == b.storage_offset()
    )


def deduplicate_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remove duplicate keys sharing identical tensor storage (required by `safetensors.torch.save_file`)."""
    seen: set[tuple[int, int, tuple[int, ...], torch.dtype]] = set()
    deduped: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        sig = _tensor_storage_key(tensor)
        if sig in seen:
            continue
        seen.add(sig)
        deduped[key] = tensor
    return deduped


def _strip_weight_suffix(key: str) -> str:
    return key[: -len(".weight")] if key.endswith(".weight") else key


def _tensor_nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def quantize_aux_state_dict(
    aux_sd: dict[str, torch.Tensor],
    embed_key: str,
    lm_head_key: str | None = None,
    bits: int = 4,
    group_size: int = 64,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Quantize embedding (and untied LM head) weights in an auxiliary state dict.

    Replaces `embed_key` (and `lm_head_key`, when present and not sharing storage with `embed_key`)
    with `<prefix>.qweight`, `<prefix>.scales`, and (for INT4) `<prefix>.zeros`. All other
    auxiliary tensors (e.g. final RMSNorm weight, `lm_head.bias`) are preserved untouched.

    Returns `(new_sd, aux_quant_meta)` ready for atomic safetensors serialization and manifest storage.
    """
    if bits not in (4, 8):
        raise ValueError(f"quantize_aux_state_dict supports bits in (4, 8), got {bits}")
    if bits == 4 and group_size <= 0:
        raise ValueError(f"group_size must be positive for INT4, got {group_size}")
    if embed_key not in aux_sd:
        raise KeyError(f"embed_key {embed_key!r} not found in aux_sd (keys: {list(aux_sd.keys())})")

    embed_w = aux_sd[embed_key]
    embed_prefix = _strip_weight_suffix(embed_key)
    lm_head_prefix = _strip_weight_suffix(lm_head_key) if lm_head_key is not None else None

    has_lm_head = lm_head_key is not None and lm_head_key in aux_sd
    if not has_lm_head:
        tied = True
    else:
        assert lm_head_key is not None
        tied = _shares_storage(embed_w, aux_sd[lm_head_key])

    # Compute deduplicated original byte footprint across aux_sd
    seen_orig: set[tuple[int, int, tuple[int, ...], torch.dtype]] = set()
    original_bytes = 0
    for tensor in aux_sd.values():
        sig = _tensor_storage_key(tensor)
        if sig not in seen_orig:
            seen_orig.add(sig)
            original_bytes += _tensor_nbytes(tensor)

    new_sd: dict[str, torch.Tensor] = {}
    shapes: dict[str, list[int]] = {embed_key: list(embed_w.shape)}

    def _pack_into(prefix: str, weight: torch.Tensor) -> None:
        if bits == 4:
            qw, sc, zr = pack_int4_grouped(weight, group_size=group_size)
            new_sd[f"{prefix}.qweight"] = qw
            new_sd[f"{prefix}.scales"] = sc
            new_sd[f"{prefix}.zeros"] = zr
        else:
            qw, sc = pack_int8_per_row(weight)
            new_sd[f"{prefix}.qweight"] = qw
            new_sd[f"{prefix}.scales"] = sc

    _pack_into(embed_prefix, embed_w)

    if lm_head_key is not None:
        if tied:
            shapes[lm_head_key] = list(embed_w.shape)
        elif has_lm_head:
            assert lm_head_prefix is not None
            lm_w = aux_sd[lm_head_key]
            shapes[lm_head_key] = list(lm_w.shape)
            _pack_into(lm_head_prefix, lm_w)

    # Preserve all remaining auxiliary tensors (final norm, optional bias, etc.) untouched
    skip_keys = {embed_key}
    if lm_head_key is not None:
        skip_keys.add(lm_head_key)
    for k, v in aux_sd.items():
        if k not in skip_keys:
            new_sd[k] = v

    quantized_bytes = sum(_tensor_nbytes(t) for t in new_sd.values())
    bytes_saved = original_bytes - quantized_bytes
    compression_ratio = round(original_bytes / max(1, quantized_bytes), 4)

    aux_quant_meta: dict[str, Any] = {
        "bits": int(bits),
        "group_size": int(group_size),
        "embed_key": embed_key,
        "embed_prefix": embed_prefix,
        "lm_head_key": lm_head_key,
        "lm_head_prefix": lm_head_prefix,
        "tied": tied,
        "shapes": shapes,
        "original_bytes": original_bytes,
        "quantized_bytes": quantized_bytes,
        "bytes_saved": bytes_saved,
        "compression_ratio": compression_ratio,
    }
    return new_sd, aux_quant_meta
