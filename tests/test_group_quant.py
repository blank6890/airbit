"""Unit tests for GroupQuantLinear (2/3/4-bit group quantization) and GroupQuant Triton/reference kernels."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from airbit.quant.group_quant import (
    GroupQuantInitResult,
    GroupQuantLinear,
    clamp_group_quant_scales_,
    pack_group_uint,
    packed_row_bytes,
    unpack_group_uint,
)
from airbit.runtime.triton_kernel import (
    is_triton_available,
    packed_group_quant_forward_triton,
    reference_group_quant_forward,
)


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize(
    "out_features,in_features",
    [
        (1, 1),
        (4, 3),
        (5, 7),
        (8, 8),
        (16, 13),
        (19, 73),
        (32, 64),
        (48, 128),
    ],
)
def test_pack_unpack_group_uint_roundtrip(bits: int, out_features: int, in_features: int) -> None:
    torch.manual_seed(bits * 1000 + out_features * 17 + in_features)
    qmax = (1 << bits) - 1
    q_int = torch.randint(0, qmax + 1, (out_features, in_features), dtype=torch.uint8)

    packed = pack_group_uint(q_int, bits)
    assert packed.dtype == torch.uint8
    assert packed.is_contiguous()
    assert packed.shape == (out_features, packed_row_bytes(in_features, bits))

    if bits == 4:
        assert packed.shape[1] == math.ceil(in_features / 2)
    elif bits == 2:
        assert packed.shape[1] == math.ceil(in_features / 4)
    elif bits == 3:
        assert packed.shape[1] == math.ceil(in_features / 8) * 3

    unpacked = unpack_group_uint(packed, in_features, bits)
    assert unpacked.dtype == torch.uint8
    assert unpacked.shape == (out_features, in_features)
    assert torch.equal(unpacked, q_int)


def test_pack_group_uint_exact_bit_layouts() -> None:
    # bits=4: low nibble = even, high nibble = odd
    q4 = torch.tensor([[3, 12, 5, 15]], dtype=torch.uint8)
    p4 = pack_group_uint(q4, bits=4)
    assert p4.tolist() == [[3 | (12 << 4), 5 | (15 << 4)]]

    # bits=2: shifts 0, 2, 4, 6
    q2 = torch.tensor([[1, 2, 3, 0]], dtype=torch.uint8)
    p2 = pack_group_uint(q2, bits=2)
    assert p2.tolist() == [[1 | (2 << 2) | (3 << 4) | (0 << 6)]]

    # bits=3: 8 weights into 3 bytes little-endian (24 bits, zero wasted bits)
    q3 = torch.tensor([[5, 3, 7, 1, 6, 2, 4, 0]], dtype=torch.uint8)
    p3 = pack_group_uint(q3, bits=3)
    assert p3.shape == (1, 3)
    expected_word = 5 | (3 << 3) | (7 << 6) | (1 << 9) | (6 << 12) | (2 << 15) | (4 << 18) | (0 << 21)
    assert p3.tolist() == [
        [expected_word & 0xFF, (expected_word >> 8) & 0xFF, (expected_word >> 16) & 0xFF]
    ]
    assert torch.equal(unpack_group_uint(p3, 8, bits=3), q3)


def test_pack_unpack_validation_errors() -> None:
    q = torch.zeros((4, 8), dtype=torch.uint8)
    with pytest.raises(ValueError, match="Unsupported bits"):
        pack_group_uint(q, bits=5)
    with pytest.raises(ValueError, match="2D"):
        pack_group_uint(torch.zeros((8,), dtype=torch.uint8), bits=4)
    with pytest.raises(ValueError, match="Expected 2D uint8"):
        unpack_group_uint(torch.zeros((4, 4), dtype=torch.int32), 8, bits=4)
    with pytest.raises(ValueError, match="bytes/row"):
        unpack_group_uint(torch.zeros((4, 2), dtype=torch.uint8), 8, bits=4)


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("lora_rank", [0, 8])
@pytest.mark.parametrize(
    "in_features,out_features,group_size",
    [
        (128, 96, 64),
        (73, 55, 32),  # non-multiple of group_size and non-multiple of 8
    ],
)
def test_group_quant_qat_packed_exact_parity(
    bits: int,
    has_bias: bool,
    lora_rank: int,
    in_features: int,
    out_features: int,
    group_size: int,
) -> None:
    torch.manual_seed(bits * 97 + in_features * 13 + out_features * 7 + lora_rank)
    linear = nn.Linear(in_features, out_features, bias=has_bias)
    mod, init_res = GroupQuantLinear.from_linear(
        linear,
        bits=bits,
        group_size=group_size,
        storage_dtype=torch.float32,
        lora_rank=0,
    )
    assert isinstance(init_res, GroupQuantInitResult)
    assert init_res.bits == bits
    assert init_res.group_size == group_size
    assert init_res.rel_error >= 0.0
    assert init_res.weighted_rel_error == pytest.approx(init_res.rel_error)

    x = torch.randn(2, 5, in_features, dtype=torch.float32)

    if lora_rank > 0:
        y_before_lora = mod(x)
        mod.attach_lora(rank=lora_rank, alpha=float(lora_rank * 2))
        # Zero-initialized lora_b must preserve output identically upon attach
        y_after_attach = mod(x)
        assert torch.allclose(y_before_lora, y_after_attach, atol=1e-6)
        # Populate non-zero lora_b to actively verify LoRA residual parity across pack/unpack
        with torch.no_grad():
            mod.lora_b.normal_(mean=0.0, std=0.05)

    y_qat = mod(x)
    assert not mod.is_packed
    assert mod.weight is not None
    assert mod.qweight is None

    mod.pack()
    assert mod.is_packed
    assert mod.weight is None
    assert mod.qweight is not None and mod.qweight.dtype == torch.uint8
    assert mod.qweight.shape == (out_features, packed_row_bytes(in_features, bits))
    # Idempotent pack
    mod.pack()

    y_packed = mod(x)
    assert y_packed.shape == (2, 5, out_features)
    assert torch.allclose(y_qat, y_packed, atol=1e-5)

    mod.unpack_to_qat()
    assert not mod.is_packed
    assert mod.weight is not None
    assert mod.qweight is None
    # Idempotent unpack
    mod.unpack_to_qat()

    y_unpacked = mod(x)
    assert torch.allclose(y_packed, y_unpacked, atol=1e-5)


@pytest.mark.parametrize("storage_dtype", [torch.bfloat16, torch.float16])
def test_group_quant_low_precision_dtypes_and_edge_cases(storage_dtype: torch.dtype) -> None:
    torch.manual_seed(123)
    linear = nn.Linear(70, 48, bias=True)
    mod, _ = GroupQuantLinear.from_linear(
        linear, bits=3, group_size=32, storage_dtype=storage_dtype, lora_rank=4
    )
    with torch.no_grad():
        assert mod.lora_b is not None
        mod.lora_b.fill_(0.02)

    x = torch.randn(2, 4, 70, dtype=storage_dtype)
    y_qat = mod(x)
    mod.pack()
    y_packed = mod(x)
    assert y_packed.dtype == storage_dtype
    assert torch.allclose(y_qat.float(), y_packed.float(), atol=1e-5)

    # Zero input produces exact bias
    x_zero = torch.zeros(1, 70, dtype=storage_dtype)
    y_zero = mod(x_zero)
    assert torch.allclose(y_zero.float(), mod.bias.float().unsqueeze(0), atol=1e-3)

    # Empty batch
    x_empty = torch.empty(0, 70, dtype=storage_dtype)
    y_empty = mod(x_empty)
    assert y_empty.shape == (0, 48)
    assert y_empty.dtype == storage_dtype

    # Constant / all-zero linear layer must not produce NaNs
    zero_lin = nn.Linear(64, 32, bias=False)
    nn.init.zeros_(zero_lin.weight)
    z_mod, z_res = GroupQuantLinear.from_linear(zero_lin, bits=2, group_size=32, storage_dtype=storage_dtype)
    assert z_res.rel_error == 0.0
    z_mod.pack()
    z_out = z_mod(torch.randn(2, 64, dtype=storage_dtype))
    assert torch.isfinite(z_out).all()
    assert torch.allclose(z_out.float(), torch.zeros_like(z_out.float()), atol=1e-6)


def test_group_quant_meta_device_and_effective_bpw() -> None:
    with torch.device("meta"):
        m = GroupQuantLinear(128, 64, bits=3, group_size=64, bias=True, lora_rank=4)
        m.pack()
        assert m.is_packed
        assert m.qweight is not None and m.qweight.is_meta
        assert m.qweight.shape == (64, packed_row_bytes(128, 3))

    m2 = GroupQuantLinear(256, 256, bits=2, group_size=64, bias=False)
    m3 = GroupQuantLinear(256, 256, bits=3, group_size=64, bias=False)
    m4 = GroupQuantLinear(256, 256, bits=4, group_size=64, bias=False)
    assert m2.effective_bpw == pytest.approx(2.5)
    assert m3.effective_bpw == pytest.approx(3.5)
    assert m4.effective_bpw == pytest.approx(4.5)

    m4_bias = GroupQuantLinear(256, 256, bits=4, group_size=64, bias=True)
    assert m4_bias.effective_bpw == pytest.approx(4.5 + 16 / 256)

    m4_lora = GroupQuantLinear(256, 256, bits=4, group_size=64, bias=False, lora_rank=8)
    assert m4_lora.effective_bpw == pytest.approx(4.5 + (16 * 8 * 512) / (256 * 256))
    assert "mode=qat" in repr(m4_lora)
    assert "lora_rank=8" in repr(m4_lora)


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("in_features,group_size", [(128, 64), (75, 32)])
def test_imatrix_weighted_from_linear_improves_skewed_channel_error(
    bits: int,
    in_features: int,
    group_size: int,
) -> None:
    torch.manual_seed(2026 + bits * 31 + in_features)
    out_features = 64
    linear = nn.Linear(in_features, out_features, bias=False)
    with torch.no_grad():
        # Heavy-tailed weights on low-importance channels plus regular weights on salient channels
        w = torch.randn(out_features, in_features) * 0.25
        # Create skewed channel importance: 4 salient channels per group with 200x energy
        imp = torch.full((in_features,), 0.01)
        salient_idx = torch.arange(0, in_features, max(1, group_size // 4))
        imp[salient_idx] = 100.0
        # Inject outliers on non-salient channels so unweighted quantization wastes dynamic range
        non_salient = torch.ones(in_features, dtype=torch.bool)
        non_salient[salient_idx] = False
        outlier_mask = (torch.rand(out_features, in_features) < 0.08) & non_salient.unsqueeze(0)
        w[outlier_mask] *= 10.0
        linear.weight.copy_(w)

    mod_unw, res_unw = GroupQuantLinear.from_linear(
        linear, bits=bits, group_size=group_size, act_importance=None, storage_dtype=torch.float32
    )
    mod_imp, res_imp = GroupQuantLinear.from_linear(
        linear, bits=bits, group_size=group_size, act_importance=imp, storage_dtype=torch.float32
    )

    # Measure true activation-weighted squared error sum_j I_j (w - w_hat)^2
    mod_unw.pack()
    mod_imp.pack()
    eye = torch.eye(in_features, dtype=torch.float32)
    w_hat_unw = mod_unw(eye).T
    w_hat_imp = mod_imp(eye).T
    w_ref = linear.weight.detach()

    err_unw = float((((w_ref - w_hat_unw) ** 2) * imp.unsqueeze(0)).sum().item())
    err_imp = float((((w_ref - w_hat_imp) ** 2) * imp.unsqueeze(0)).sum().item())
    assert err_imp < err_unw

    # Also verify actual activation output MSE on samples drawn with E[x_j^2] == imp_j
    x_cal = torch.randn(64, in_features) * torch.sqrt(imp).unsqueeze(0)
    y_ref = linear(x_cal)
    mse_unw = float((y_ref - mod_unw(x_cal)).pow(2).mean().item())
    mse_imp = float((y_ref - mod_imp(x_cal)).pow(2).mean().item())
    assert mse_imp < mse_unw
    assert res_imp.weighted_rel_error < res_unw.rel_error or err_imp < err_unw


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize(
    "x_shape,in_features,out_features,group_size",
    [
        ((1, 64), 64, 48, 32),      # decode M=1, aligned
        ((2, 3, 73), 73, 55, 32),   # 3D batch, non-multiple of 8 & group_size
        ((20, 128), 128, 96, 64),   # prefill M=20
        ((1, 7), 7, 13, 16),        # smaller than 1 block / 1 group
    ],
)
def test_reference_group_quant_forward_matches_packed(
    bits: int,
    has_bias: bool,
    x_shape: tuple[int, ...],
    in_features: int,
    out_features: int,
    group_size: int,
) -> None:
    torch.manual_seed(bits * 331 + in_features * 19 + out_features)
    linear = nn.Linear(in_features, out_features, bias=has_bias)
    mod, _ = GroupQuantLinear.from_linear(
        linear, bits=bits, group_size=group_size, storage_dtype=torch.float32
    )
    mod.pack()
    assert mod.qweight is not None

    x = torch.randn(*x_shape, dtype=torch.float32)
    y_mod = mod(x)
    y_ref = reference_group_quant_forward(
        x,
        qweight=mod.qweight,
        scales=mod.scales,
        zeros=mod.zeros,
        in_features=in_features,
        bits=bits,
        group_size=group_size,
        bias=mod.bias,
        block_k=16,
    )
    assert y_ref.shape == (*x_shape[:-1], out_features)
    assert torch.allclose(y_ref, y_mod, atol=1e-5)


def test_triton_group_quant_availability_and_cuda_parity() -> None:
    if not is_triton_available():
        x = torch.randn(1, 64)
        qw = torch.zeros((32, packed_row_bytes(64, 4)), dtype=torch.uint8)
        sc = torch.ones((32, 1))
        zr = torch.zeros((32, 1))
        with pytest.raises(RuntimeError, match="Triton"):
            packed_group_quant_forward_triton(x, qw, sc, zr, in_features=64, bits=4, group_size=64)
        return

    for bits in (2, 3, 4):
        for m_tokens in (1, 20):
            torch.manual_seed(bits * 100 + m_tokens)
            in_f, out_f, gs = 73, 55, 32
            lin = nn.Linear(in_f, out_f, bias=True).cuda()
            mod, _ = GroupQuantLinear.from_linear(
                lin, bits=bits, group_size=gs, storage_dtype=torch.float32
            )
            mod.pack()
            assert mod.qweight is not None
            x = torch.randn(m_tokens, in_f, device="cuda", dtype=torch.float32)
            mod.runtime_backend = "torch"
            y_torch = mod(x)
            y_tri = packed_group_quant_forward_triton(
                x,
                mod.qweight,
                mod.scales,
                mod.zeros,
                in_features=in_f,
                bits=bits,
                group_size=gs,
                bias=mod.bias,
            )
            assert torch.allclose(y_tri, y_torch, atol=1e-4)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_group_quant_backward_gradients_ste_and_lora(bits: int) -> None:
    torch.manual_seed(999 + bits)
    in_f, out_f, gs = 70, 48, 32
    lin = nn.Linear(in_f, out_f, bias=True)
    mod, _ = GroupQuantLinear.from_linear(
        lin, bits=bits, group_size=gs, storage_dtype=torch.float32, lora_rank=4
    )
    assert mod.weight is not None and mod.lora_a is not None and mod.lora_b is not None and mod.bias is not None
    with torch.no_grad():
        mod.lora_b.normal_(std=0.05)

    # Full QAT backward: all params receive finite non-zero gradients
    x = torch.randn(3, 5, in_f, dtype=torch.float32, requires_grad=True)
    y = mod(x)
    loss = y.pow(2).mean()
    loss.backward()

    for name, tensor in [
        ("x", x),
        ("weight", mod.weight),
        ("scales", mod.scales),
        ("zeros", mod.zeros),
        ("bias", mod.bias),
        ("lora_a", mod.lora_a),
        ("lora_b", mod.lora_b),
    ]:
        assert tensor.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(tensor.grad).all(), f"Non-finite gradient for {name}"
        assert tensor.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"

    # Scales-only QAT (frozen shadow weight): scales and zeros still receive non-zero gradients
    mod.zero_grad(set_to_none=True)
    mod.weight.requires_grad_(False)
    x2 = torch.randn(2, in_f, dtype=torch.float32)
    mod(x2).pow(2).mean().backward()
    assert mod.weight.grad is None
    assert mod.scales.grad is not None and mod.scales.grad.abs().sum().item() > 0.0
    assert mod.zeros.grad is not None and mod.zeros.grad.abs().sum().item() > 0.0

    # Packed mode with grad-enabled x & LoRA: falls back to PyTorch and propagates gradients
    mod.zero_grad(set_to_none=True)
    mod.pack()
    x3 = torch.randn(2, in_f, dtype=torch.float32, requires_grad=True)
    mod(x3).pow(2).mean().backward()
    assert x3.grad is not None and x3.grad.abs().sum().item() > 0.0
    assert mod.lora_a.grad is not None and mod.lora_a.grad.abs().sum().item() > 0.0
    assert mod.lora_b.grad is not None and mod.lora_b.grad.abs().sum().item() > 0.0

    # Packed mode with x.requires_grad=False but scales/zeros/bias trainable: gradients still flow
    mod.zero_grad(set_to_none=True)
    x4 = torch.randn(2, in_f, dtype=torch.float32, requires_grad=False)
    mod(x4).pow(2).mean().backward()
    assert mod.scales.grad is not None and mod.scales.grad.abs().sum().item() > 0.0
    assert mod.zeros.grad is not None and mod.zeros.grad.abs().sum().item() > 0.0
    assert mod.bias.grad is not None and mod.bias.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_dead_channel_all_zero_imatrix_matches_unweighted(bits: int) -> None:
    torch.manual_seed(777 + bits)
    # Use non-divisible in_features to verify padded lanes stay zero-weighted on fallback too
    in_f, out_f, gs = 73, 48, 32
    linear = nn.Linear(in_f, out_f, bias=False)

    mod_none, res_none = GroupQuantLinear.from_linear(
        linear, bits=bits, group_size=gs, act_importance=None, storage_dtype=torch.float32
    )
    mod_zero, res_zero = GroupQuantLinear.from_linear(
        linear,
        bits=bits,
        group_size=gs,
        act_importance=torch.zeros(in_f, dtype=torch.float32),
        storage_dtype=torch.float32,
    )

    assert torch.allclose(mod_zero.scales, mod_none.scales, atol=1e-6)
    assert torch.allclose(mod_zero.zeros, mod_none.zeros, atol=1e-6)
    assert res_zero.rel_error == pytest.approx(res_none.rel_error, abs=1e-6)

    # Also test partial dead group: group 0 active, group 1 dead (all-zero)
    imp_partial = torch.zeros(in_f, dtype=torch.float32)
    imp_partial[:gs] = torch.linspace(0.5, 5.0, gs)
    mod_partial, _ = GroupQuantLinear.from_linear(
        linear, bits=bits, group_size=gs, act_importance=imp_partial, storage_dtype=torch.float32
    )
    # Dead groups 1 and 2 must match unweighted fallback identically
    assert torch.allclose(mod_partial.scales[:, 1:], mod_none.scales[:, 1:], atol=1e-6)
    assert torch.allclose(mod_partial.zeros[:, 1:], mod_none.zeros[:, 1:], atol=1e-6)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_group_quant_negative_and_tiny_scale_clamp_protection(bits: int) -> None:
    """Negative/zero/tiny scales stay clamped >= 1e-6 in _fake_quant_weight, pack(), and post-step clamp."""
    torch.manual_seed(404 + bits)
    linear = nn.Linear(64, 32, bias=True)
    mod, _ = GroupQuantLinear.from_linear(linear, bits=bits, group_size=32, storage_dtype=torch.float32)

    # Inject negative, zero, and sub-floor scales to simulate unstable optimizer steps
    with torch.no_grad():
        mod.scales[0, 0] = -0.5
        mod.scales[1, 0] = 0.0
        mod.scales[2, 1] = 1e-12

    x = torch.randn(2, 4, 64, dtype=torch.float32)
    w_hat = mod._fake_quant_weight(torch.float32)
    assert torch.isfinite(w_hat).all()
    y_qat = mod(x)
    assert torch.isfinite(y_qat).all()

    # pack() must clamp scales in-place to >= 1e-6 and preserve exact QAT <-> Packed parity
    mod.pack()
    assert torch.isfinite(mod.scales).all()
    assert (mod.scales >= torch.tensor(1e-6, dtype=mod.scales.dtype)).all()
    y_packed = mod(x)
    assert torch.isfinite(y_packed).all()
    assert torch.allclose(y_qat, y_packed, atol=1e-5)

    # Unpack, run aggressive AdamW steps + clamp_group_quant_scales_, verify scales stay >= 1e-6
    mod.unpack_to_qat()
    opt = torch.optim.AdamW(mod.parameters(), lr=1.0)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = mod(x).pow(2).mean()
        loss.backward()
        opt.step()
        clamp_group_quant_scales_(mod)
        assert torch.isfinite(mod.scales).all()
        assert (mod.scales >= torch.tensor(1e-6, dtype=mod.scales.dtype)).all()
        assert torch.isfinite(mod(x)).all()
