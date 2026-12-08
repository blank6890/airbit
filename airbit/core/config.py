"""Configuration schemas and BPW-to-rank mathematics for LittleBit-2 compression."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def compute_effective_bpw(
    out_features: int,
    in_features: int,
    rank: int,
    scale_bits: int = 16,
    include_bias: bool = False,
) -> float:
    """Compute effective bits-per-weight (BPW) for a LittleBitLinear layer.

    Stores:
      - U_bin: out_features * rank bits (1 bit each)
      - V_bin: in_features * rank bits (1 bit each)
      - row scale (out_features), col scale (in_features), latent scale (rank) in FP16
      - optional bias (out_features) in FP16
    """
    num_weights = out_features * in_features
    if num_weights == 0:
        return 0.0
    binary_bits = rank * (out_features + in_features)
    scale_count = out_features + in_features + rank + (out_features if include_bias else 0)
    total_bits = binary_bits + scale_bits * scale_count
    return total_bits / num_weights


def solve_rank_for_bpw(
    out_features: int,
    in_features: int,
    target_bpw: float,
    align_to: int = 32,
    min_rank: int = 16,
    scale_bits: int = 16,
) -> int:
    """Solve for the latent rank r that achieves <= target_bpw.

    Solves:
      (r * (d_out + d_in) + scale_bits * (d_out + d_in + r)) / (d_out * d_in) <= target_bpw
    and aligns r to `align_to` for clean uint32/uint64 bit-packing where matrix size allows.
    """
    max_possible = min(out_features, in_features)
    if max_possible <= 0:
        raise ValueError("Linear layer dimensions must be positive.")

    # For very small synthetic/test matrices, relax alignment cleanly.
    effective_align = align_to if max_possible >= align_to else 1
    effective_min = min(min_rank, max_possible)

    numerator = target_bpw * (out_features * in_features) - scale_bits * (
        out_features + in_features
    )
    denominator = out_features + in_features + scale_bits
    raw_rank = int(numerator // denominator)

    if effective_align > 1:
        aligned_rank = (raw_rank // effective_align) * effective_align
        effective_min = max(effective_align, ((effective_min + effective_align - 1) // effective_align) * effective_align)
        effective_min = min(effective_min, (max_possible // effective_align) * effective_align or max_possible)
        rank = max(effective_min, min(aligned_rank, max_possible))
        if rank > max_possible:
            rank = max_possible
    else:
        rank = max(effective_min, min(raw_rank, max_possible))

    return max(1, rank)


@dataclass
class CompressionConfig:
    """Configuration for Stage 1-2 streaming LittleBit-2 conversion."""

    model_id: str
    output_dir: str
    target_bpw: float = 0.5
    use_itq: bool = True
    itq_iters: int = 50
    svid_iters: int = 3
    align_rank_to: int = 32
    min_rank: int = 32
    device: str = "auto"
    compute_dtype: str = "float32"  # SVD / Joint-ITQ runs in fp32 for stability
    storage_dtype: str = "bfloat16"
    keep_embed_bits: int = 8  # Embeddings & LM head stay >= 4/8 bit
    layer_range: tuple[int, int] | None = None  # Optional subset for testing
    sensitive_layer_bpw_boost: float = 0.0  # Extra BPW for first/last layers
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DistillConfig:
    """Configuration for Stage 3a streaming block-wise MSE distillation."""

    teacher_model_id: str
    student_dir: str
    output_dir: str
    dataset_path: str | None = None
    num_samples: int = 128
    seq_len: int = 512
    batch_size: int = 2
    epochs_per_block: int = 2
    lr: float = 2e-3
    weight_decay: float = 0.0
    cosine_loss_weight: float = 0.1
    loss_on_block_delta: bool = True  # Measure loss on the block's residual update (False = full outputs)
    device: str = "auto"
    dtype: str = "bfloat16"
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QATConfig:
    """Configuration for Stage 3b offline top-K logit caching & Stage 4 QAT."""

    student_dir: str
    logit_cache_dir: str
    output_dir: str
    top_k: int = 64
    temperature: float = 1.0
    kl_weight: float = 0.8
    ce_weight: float = 0.2
    lr: float = 5e-4
    batch_size: int = 1
    grad_accum_steps: int = 8
    max_steps: int = 500
    chunk_size: int = 128  # Sequence chunk size for chunked KL loss
    kd_tail_bucket: bool = True  # KL over top-K + merged "rest" bucket (False = legacy top-K renorm)
    gradient_checkpointing: bool = True
    use_8bit_adam: bool = False
    cpu_offload_optimizer: bool = False
    device: str = "auto"
    dtype: str = "bfloat16"
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
