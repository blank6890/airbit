"""AirBit: Low-VRAM streaming sub-1-bit LLM compression and distillation."""

__version__ = "0.1.0"

from airbit.core.config import CompressionConfig, DistillConfig, QATConfig
from airbit.core.hardware import HardwareProfile, detect_hardware

__all__ = [
    "__version__",
    "CompressionConfig",
    "DistillConfig",
    "QATConfig",
    "HardwareProfile",
    "detect_hardware",
]
