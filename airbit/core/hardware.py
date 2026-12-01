"""Hardware auto-detection and low-cost memory/disk budget planner."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path

import psutil
import torch


@dataclass
class HardwareProfile:
    os_name: str
    cpu_model: str
    cpu_cores_logical: int
    cpu_cores_physical: int
    simd_flags: list[str]
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    cuda_available: bool
    cuda_device_name: str | None
    cuda_vram_total_gb: float
    mps_available: bool
    recommended_device: str
    recommended_dtype: str


def _detect_cpu_model_and_simd() -> tuple[str, list[str]]:
    cpu_model = platform.processor() or "Unknown CPU"
    simd_flags: list[str] = []
    interesting = {"avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_bf16", "neon", "asimd"}

    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        try:
            text = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.startswith("model name") and ":" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                elif (line.startswith("flags") or line.startswith("Features")) and ":" in line:
                    flags = set(line.split(":", 1)[1].strip().lower().split())
                    simd_flags = sorted(flags.intersection(interesting))
                    break
        except OSError:
            pass

    return cpu_model, simd_flags


def detect_hardware(workdir: str | Path = ".") -> HardwareProfile:
    """Inspect CPU, RAM, disk, and GPU capabilities."""
    cpu_model, simd_flags = _detect_cpu_model_and_simd()
    vm = psutil.virtual_memory()
    disk_path = Path(workdir).resolve()
    if not disk_path.exists():
        disk_path = Path.cwd()
    disk = shutil.disk_usage(disk_path)

    cuda_avail = torch.cuda.is_available()
    cuda_name: str | None = None
    cuda_vram_gb = 0.0
    if cuda_avail:
        props = torch.cuda.get_device_properties(0)
        cuda_name = props.name
        cuda_vram_gb = props.total_memory / (1024**3)

    mps_avail = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

    if cuda_avail:
        rec_device = "cuda"
        rec_dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    elif mps_avail:
        rec_device = "mps"
        rec_dtype = "float16"
    else:
        rec_device = "cpu"
        rec_dtype = "bfloat16"

    return HardwareProfile(
        os_name=f"{platform.system()} {platform.release()}",
        cpu_model=cpu_model,
        cpu_cores_logical=os.cpu_count() or 1,
        cpu_cores_physical=psutil.cpu_count(logical=False) or (os.cpu_count() or 1),
        simd_flags=simd_flags,
        ram_total_gb=vm.total / (1024**3),
        ram_available_gb=vm.available / (1024**3),
        disk_free_gb=disk.free / (1024**3),
        cuda_available=cuda_avail,
        cuda_device_name=cuda_name,
        cuda_vram_total_gb=cuda_vram_gb,
        mps_available=mps_avail,
        recommended_device=rec_device,
        recommended_dtype=rec_dtype,
    )


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    dtype = mapping.get(dtype_name.lower())
    if dtype is None:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    if device.type == "cpu" and dtype == torch.float16:
        # float16 matmuls are poorly supported on many CPUs; prefer bfloat16/float32
        return torch.bfloat16
    return dtype


@dataclass
class JobBudgetEstimate:
    params_billions: float
    target_bpw: float
    fp16_teacher_gb: float
    single_layer_fp16_gb: float
    packed_output_gb: float
    stage2_peak_mem_gb: float
    stage3a_blockwise_peak_mem_gb: float
    stage4_qat_full_gpu_mem_gb: float
    stage4_qat_cpu_offload_gpu_mem_gb: float
    stage4_qat_cpu_offload_ram_gb: float
    recommended_qat_strategy: str
    fits_streaming_convert: bool


def estimate_job_budget(
    hw: HardwareProfile,
    params_billions: float,
    num_layers: int,
    target_bpw: float = 0.5,
    embed_gb_at_8bit: float = 0.6,
) -> JobBudgetEstimate:
    """Estimate memory and storage footprint across AirBit pipeline stages."""
    fp16_teacher_gb = params_billions * 2.0
    single_layer_fp16_gb = fp16_teacher_gb / max(1, num_layers)

    # Packed binary transformer weights + FP16 multi-scale overhead + 8-bit embeddings
    packed_weights_gb = (params_billions * 1e9 * target_bpw) / 8.0 / (1024**3)
    packed_output_gb = packed_weights_gb + embed_gb_at_8bit

    # Stage 2 runs SVD + Joint-ITQ in fp32 on one linear projection at a time
    stage2_peak_mem_gb = max(1.0, single_layer_fp16_gb * 3.0)
    # Stage 3a holds 1 teacher block + 1 student block + activations
    stage3a_blockwise_peak_mem_gb = max(1.5, single_layer_fp16_gb * 3.5)

    # Stage 4 QAT: trainable latent params ≈ target_bpw * total_params (since binary U,V use 1 bit/param)
    trainable_params_b = params_billions * min(1.0, target_bpw * 1.15)
    # Full GPU QAT: bf16 weights (2B) + bf16 grads (2B) + 8-bit Adam states (2B) + activations (~1.5 GB)
    stage4_qat_full_gpu_mem_gb = trainable_params_b * 6.0 + 1.5
    # CPU-Offloaded Optimizer QAT (Phase 4c): GPU holds only bf16 weights (2B) + O(1 layer) grad + activations
    stage4_qat_cpu_offload_gpu_mem_gb = trainable_params_b * 2.0 + single_layer_fp16_gb + 1.5
    # CPU RAM holds FP32 master + exp_avg + exp_avg_sq + grad_accum (16 bytes/param)
    stage4_qat_cpu_offload_ram_gb = trainable_params_b * 16.0

    accel_mem = hw.cuda_vram_total_gb if hw.cuda_available else hw.ram_available_gb
    fits_convert = accel_mem >= stage2_peak_mem_gb or hw.ram_available_gb >= stage2_peak_mem_gb

    if not hw.cuda_available:
        strategy = (
            "CPU/Local: Run Stage 1-2 conversion & packed SIMD inference locally; "
            "run Stage 3-4 QAT on Google Colab Pro (T4/L4/A100)."
        )
    elif hw.cuda_vram_total_gb >= stage4_qat_full_gpu_mem_gb:
        strategy = "Full-GPU QAT (bf16 + 8-bit Adam + gradient checkpointing)"
    elif hw.cuda_vram_total_gb >= stage4_qat_cpu_offload_gpu_mem_gb:
        strategy = (
            "CPU-Offloaded Optimizer QAT (--cpu-offload-optimizer + gradient checkpointing, "
            "0 optimizer VRAM)"
        )
    elif hw.cuda_vram_total_gb >= stage3a_blockwise_peak_mem_gb:
        strategy = "Block-Wise Streaming Distillation + CPU-Offloaded QAT"
    else:
        strategy = "Streaming Conversion + Block-Wise Distillation only (low VRAM mode)"

    return JobBudgetEstimate(
        params_billions=params_billions,
        target_bpw=target_bpw,
        fp16_teacher_gb=fp16_teacher_gb,
        single_layer_fp16_gb=single_layer_fp16_gb,
        packed_output_gb=packed_output_gb,
        stage2_peak_mem_gb=stage2_peak_mem_gb,
        stage3a_blockwise_peak_mem_gb=stage3a_blockwise_peak_mem_gb,
        stage4_qat_full_gpu_mem_gb=stage4_qat_full_gpu_mem_gb,
        stage4_qat_cpu_offload_gpu_mem_gb=stage4_qat_cpu_offload_gpu_mem_gb,
        stage4_qat_cpu_offload_ram_gb=stage4_qat_cpu_offload_ram_gb,
        recommended_qat_strategy=strategy,
        fits_streaming_convert=fits_convert,
    )
