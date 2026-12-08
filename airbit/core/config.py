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
    """Configuration for Stage 1-2 streaming LittleBit-2 / AirBit-IQ hybrid conversion."""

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
    quant_preset: str = "littlebit"  # "littlebit" | "hybrid_3gb" | "hybrid_compact"
    imatrix_path: str | None = None
    group_size: int = 64
    lora_rank: int = 0
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ATTENTION_LEAF_NAMES = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})


def resolve_projection_spec(
    preset: str,
    layer_idx: int,
    num_layers: int,
    suffix: str,
    cfg: CompressionConfig,
    out_features: int,
    in_features: int,
) -> dict[str, Any]:
    """Resolve the quantization specification for a single transformer linear projection.

    Presets:
      - ``"littlebit"``: Pure LittleBit-2 sub-1-bit factorization across all projections.
      - ``"hybrid_3gb"``: Edge layers -> 4-bit GroupQuant; middle attention -> 3-bit GroupQuant;
        middle MLP -> 2-bit GroupQuant (``down_proj`` upgraded to 3-bit when ``target_bpw >= 2.5``).
      - ``"hybrid_compact"``: Edge layers -> 3-bit GroupQuant; middle attention -> 2-bit GroupQuant;
        middle MLP -> imatrix-weighted LittleBit-2.
    """
    is_edge = layer_idx == 0 or layer_idx == num_layers - 1
    leaf = suffix.rsplit(".", 1)[-1]
    is_attn = suffix.startswith("self_attn.") or leaf in _ATTENTION_LEAF_NAMES

    layer_bpw = cfg.target_bpw
    if cfg.sensitive_layer_bpw_boost > 0 and is_edge:
        layer_bpw += cfg.sensitive_layer_bpw_boost

    group_size = int(cfg.group_size)
    if preset in ("hybrid_3gb", "hybrid_compact") and group_size <= 0:
        raise ValueError(f"group_size must be positive for preset={preset!r}, got {group_size}")

    spec: dict[str, Any]
    if preset == "littlebit":
        rank = solve_rank_for_bpw(
            out_features=out_features,
            in_features=in_features,
            target_bpw=layer_bpw,
            align_to=cfg.align_rank_to,
            min_rank=cfg.min_rank,
        )
        spec = {
            "type": "littlebit",
            "target_bpw": float(layer_bpw),
            "rank": int(rank),
        }
    elif preset == "hybrid_3gb":
        if is_edge:
            spec = {
                "type": "group_quant",
                "bits": 4,
                "group_size": group_size,
            }
        elif is_attn:
            spec = {
                "type": "group_quant",
                "bits": 3,
                "group_size": group_size,
            }
        else:
            mlp_group = min(32, group_size)
            bits = 3 if (leaf == "down_proj" and cfg.target_bpw >= 2.5) else 2
            spec = {
                "type": "group_quant",
                "bits": bits,
                "group_size": mlp_group,
            }
    elif preset == "hybrid_compact":
        if is_edge:
            spec = {
                "type": "group_quant",
                "bits": 3,
                "group_size": group_size,
            }
        elif is_attn:
            spec = {
                "type": "group_quant",
                "bits": 2,
                "group_size": min(32, group_size),
            }
        else:
            mlp_bpw = max(cfg.target_bpw, 0.75) if cfg.target_bpw <= 0.5 else cfg.target_bpw
            rank = solve_rank_for_bpw(
                out_features=out_features,
                in_features=in_features,
                target_bpw=mlp_bpw,
                align_to=cfg.align_rank_to,
                min_rank=cfg.min_rank,
            )
            spec = {
                "type": "littlebit",
                "target_bpw": float(mlp_bpw),
                "rank": int(rank),
            }
    else:
        raise ValueError(
            f"Unknown quant_preset={preset!r}; expected one of ('littlebit', 'hybrid_3gb', 'hybrid_compact')"
        )

    if cfg.lora_rank > 0:
        spec["lora_rank"] = int(cfg.lora_rank)

    return spec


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
    freeze_embeddings: bool = True
    train_mode: str = "full"  # "full" | "scales" | "lora"
    lora_rank: int = 0
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    lr_schedule: str = "cosine"  # "cosine" | "constant"
    tau_start: float = 1.0
    tau_end: float = 4.0
    use_amp_fp16: bool = False  # auto-enabled in trainer when cuda + float16
    device: str = "auto"
    dtype: str = "bfloat16"
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
