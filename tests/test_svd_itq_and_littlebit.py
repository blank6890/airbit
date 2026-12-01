"""Tests for Joint-ITQ + Dual-SVID initialization and LittleBitLinear QAT / packed parity."""

import torch
import torch.nn as nn

from airbit.quant.littlebit_linear import LittleBitLinear
from airbit.quant.svd_itq import initialize_littlebit_weights


def test_joint_itq_dual_svid_reduces_error_on_low_rank_matrix() -> None:
    torch.manual_seed(0)
    # Construct a structured weight matrix with spiky singular structure (like LLM layers)
    a = torch.randn(128, 24)
    b = torch.randn(24, 128)
    w = a @ b + 0.05 * torch.randn(128, 128)

    res = initialize_littlebit_weights(w, rank=32, use_itq=True, itq_iters=30, svid_iters=3)
    assert res.rank == 32
    assert res.spectral_energy_ratio > 0.9
    # Joint-ITQ should meaningfully reduce binary quantization distortion vs unrotated SVD
    assert res.rel_error_after_itq < res.rel_error_before_itq - 0.05
    assert res.rel_error_after_itq < 0.65


def test_littlebit_linear_packed_exact_parity_and_gradients() -> None:
    torch.manual_seed(1)
    orig = nn.Linear(128, 96, bias=True)
    lb, _ = LittleBitLinear.from_linear(
        orig,
        rank=32,
        use_itq=True,
        itq_iters=20,
        storage_dtype=torch.float32,
    )

    x = torch.randn(2, 8, 128, requires_grad=True)
    y_qat = lb(x)
    assert y_qat.shape == (2, 8, 96)

    # Verify SmoothSign STE gradients flow to all trainable parameters
    y_qat.pow(2).mean().backward()
    assert lb.u_latent is not None and lb.u_latent.grad is not None
    assert lb.v_latent is not None and lb.v_latent.grad is not None
    assert lb.u_latent.grad.abs().sum() > 0
    assert lb.v_latent.grad.abs().sum() > 0
    assert lb.s_u_row.grad is not None and lb.s_v_row.grad is not None and lb.s_lat.grad is not None

    # Pack and verify bit-exact inference parity + shadow parameter removal
    with torch.no_grad():
        x_eval = torch.randn(2, 8, 128)
        y_before_pack = lb(x_eval)
        lb.pack()
        assert lb.is_packed
        assert lb.u_latent is None and lb.v_latent is None
        assert lb.u_packed is not None and lb.u_packed.dtype == torch.uint8
        y_after_pack = lb(x_eval)
        assert torch.allclose(y_before_pack, y_after_pack, atol=1e-5)

        # Unpack back to QAT and verify parity
        lb.unpack_to_qat(dtype=torch.float32)
        assert not lb.is_packed
        y_reunpacked = lb(x_eval)
        assert torch.allclose(y_before_pack, y_reunpacked, atol=1e-5)
