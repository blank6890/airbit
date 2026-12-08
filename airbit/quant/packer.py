"""Bit-packing utilities for storing {-1, +1} binary matrices in compact uint8 bitstreams."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file


def pack_binary_matrix(mat: torch.Tensor) -> torch.Tensor:
    """Pack a 2D matrix of shape (rows, cols) into uint8 bytes (8 binary signs per byte).

    Values >= 0 map to bit 1 (+1); values < 0 map to bit 0 (-1).
    Pads `cols` to a multiple of 8 along the last dimension.
    """
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {tuple(mat.shape)}")
    rows, cols = mat.shape
    bits = (mat >= 0).to(torch.uint8)
    pad = (-cols) % 8
    if pad > 0:
        bits = torch.nn.functional.pad(bits, (0, pad), value=1)
    bits_grouped = bits.view(rows, (cols + pad) // 8, 8)
    shifts = torch.arange(8, device=mat.device, dtype=torch.uint8)
    packed = (bits_grouped << shifts).sum(dim=-1, dtype=torch.uint8)
    return packed.contiguous()


def unpack_binary_matrix(
    packed: torch.Tensor,
    cols: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpack a uint8 bitstream (rows, ceil(cols / 8)) back to {-1.0, +1.0} of shape (rows, cols)."""
    if packed.ndim != 2 or packed.dtype != torch.uint8:
        raise ValueError(f"Expected 2D uint8 tensor, got {packed.dtype} {tuple(packed.shape)}")
    rows, nbytes = packed.shape
    expected_bytes = math.ceil(cols / 8)
    if nbytes != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} bytes/row for cols={cols}, got {nbytes}")

    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).view(rows, nbytes * 8)[:, :cols]
    # Map {0, 1} -> {-1.0, +1.0}
    return bits.to(dtype).mul_(2.0).sub_(1.0)


def pack_module_weights(module: nn.Module) -> int:
    """Recursively pack every LittleBitLinear and GroupQuantLinear inside `module` in-place. Returns count packed."""
    from airbit.quant.group_quant import GroupQuantLinear
    from airbit.quant.littlebit_linear import LittleBitLinear

    count = 0
    for sub in module.modules():
        if isinstance(sub, (LittleBitLinear, GroupQuantLinear)) and not sub.is_packed:
            sub.pack()
            count += 1
    return count


def save_layer_safetensors(
    state_dict: dict[str, torch.Tensor],
    path: str | Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Atomically save a layer's tensors to safetensors on CPU."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_sd = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    save_file(cpu_sd, str(tmp_path), metadata=metadata)
    tmp_path.replace(out_path)
    return out_path


def load_layer_safetensors(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load a saved layer safetensors file onto `device`."""
    return load_file(str(path), device=str(device))


def summarize_packed_size_bytes(state_dict: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Return total byte breakdown between packed weight bitstreams and scales/zeros/norms/LoRA."""
    binary_bytes = 0
    other_bytes = 0
    for name, t in state_dict.items():
        nbytes = t.numel() * t.element_size()
        if name.endswith("_packed") or name.endswith(".qweight") or name == "qweight":
            binary_bytes += nbytes
        else:
            other_bytes += nbytes
    return {
        "binary_bytes": binary_bytes,
        "other_bytes": other_bytes,
        "total_bytes": binary_bytes + other_bytes,
    }
