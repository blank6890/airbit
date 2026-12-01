"""Core configuration, hardware profiling, model registry, and resumable checkpoints."""

from airbit.core.checkpoint import JobState, StageStatus
from airbit.core.config import (
    CompressionConfig,
    DistillConfig,
    QATConfig,
    compute_effective_bpw,
    solve_rank_for_bpw,
)
from airbit.core.hardware import HardwareProfile, detect_hardware, estimate_job_budget
from airbit.core.registry import GemmaAdapter, ModelAdapter, get_model_adapter

__all__ = [
    "CompressionConfig",
    "DistillConfig",
    "QATConfig",
    "compute_effective_bpw",
    "solve_rank_for_bpw",
    "HardwareProfile",
    "detect_hardware",
    "estimate_job_budget",
    "JobState",
    "StageStatus",
    "ModelAdapter",
    "GemmaAdapter",
    "get_model_adapter",
]
