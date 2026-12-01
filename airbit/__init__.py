"""AirBit: Low-VRAM streaming sub-1-bit LLM compression and distillation."""

__version__ = "0.2.0"

from airbit.core.config import CompressionConfig, DistillConfig, QATConfig
from airbit.core.hardware import HardwareProfile, detect_hardware
from airbit.runtime import get_runtime_status, set_default_backend
from airbit.train.cpu_offload_optim import CPUOffloadAdamW

__all__ = [
    "__version__",
    "CPUOffloadAdamW",
    "CompressionConfig",
    "DistillConfig",
    "QATConfig",
    "HardwareProfile",
    "detect_hardware",
    "get_runtime_status",
    "set_default_backend",
]
