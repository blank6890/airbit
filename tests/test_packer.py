"""Tests for uint8 bit-packing round-trips across aligned and unaligned column widths."""

import pytest
import torch

from airbit.quant.packer import pack_binary_matrix, unpack_binary_matrix


@pytest.mark.parametrize("rows,cols", [(4, 7), (8, 8), (16, 13), (32, 32), (17, 129)])
def test_pack_unpack_roundtrip(rows: int, cols: int) -> None:
    torch.manual_seed(rows * 100 + cols)
    raw = torch.randn(rows, cols)
    expected = torch.where(raw >= 0, torch.ones_like(raw), -torch.ones_like(raw))

    packed = pack_binary_matrix(raw)
    assert packed.dtype == torch.uint8
    assert packed.shape[0] == rows
    assert packed.shape[1] == (cols + 7) // 8

    unpacked = unpack_binary_matrix(packed, cols=cols, dtype=torch.float32)
    assert torch.equal(unpacked, expected)
