"""Tests verifying chunked top-K KL + CE loss matches full-vocab reference math and gradients."""

import math

import pytest
import torch
import torch.nn.functional as F

from airbit.train.chunked_kl import chunked_topk_kd_loss


def test_legacy_renormalized_chunked_kl_matches_unchunked_reference() -> None:
    torch.manual_seed(7)
    bsz, seq_len, hidden, vocab, top_k = 2, 19, 32, 128, 16
    temperature = 1.5
    kl_w, ce_w = 0.75, 0.25
    softcap = 30.0

    h1 = torch.randn(bsz, seq_len, hidden, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w1 = torch.randn(vocab, hidden, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)

    input_ids = torch.randint(0, vocab, (bsz, seq_len))
    teacher_logits = torch.randn(bsz, seq_len, vocab)
    t_logp_full = F.log_softmax(teacher_logits, dim=-1)
    t_vals, t_idx = torch.topk(t_logp_full, k=top_k, dim=-1)

    # Chunked loss with small chunk_size=5 (intentionally non-dividing)
    loss_chunked, _ = chunked_topk_kd_loss(
        hidden_states=h1,
        lm_head_weight=w1,
        input_ids=input_ids,
        teacher_topk_indices=t_idx.to(torch.int32),
        teacher_topk_logprobs=t_vals.to(torch.float32),
        chunk_size=5,
        temperature=temperature,
        kl_weight=kl_w,
        ce_weight=ce_w,
        final_logit_softcapping=softcap,
        tail_bucket=False,
    )
    loss_chunked.backward()

    # Reference unchunked calculation
    logits = F.linear(h2[:, :-1, :], w2).float()
    logits = torch.tanh(logits / softcap) * softcap
    ce_ref = F.cross_entropy(logits.reshape(-1, vocab), input_ids[:, 1:].reshape(-1))
    t_logp = F.log_softmax(t_vals[:, :-1, :].float() / temperature, dim=-1)
    s_logp_full = F.log_softmax(logits / temperature, dim=-1)
    s_logp_topk = torch.gather(s_logp_full, dim=-1, index=t_idx[:, :-1, :].long())
    kl_ref = (t_logp.exp() * (t_logp - s_logp_topk)).sum(dim=-1).mean() * (temperature**2)
    loss_ref = kl_w * kl_ref + ce_w * ce_ref
    loss_ref.backward()

    assert torch.allclose(loss_chunked, loss_ref, atol=1e-5)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5)


def _bucketed_kl_reference(teacher_logits: torch.Tensor, student_logits: torch.Tensor, top_idx: torch.Tensor, temperature: float) -> torch.Tensor:
    """Exact KL over K+1 outcomes (teacher top-K tokens + one merged 'rest' bucket) from FULL teacher logits."""
    p = F.softmax(teacher_logits / temperature, dim=-1)
    q = F.softmax(student_logits / temperature, dim=-1)
    p_top, q_top = p.gather(-1, top_idx), q.gather(-1, top_idx)
    p_b = torch.cat([p_top, (1 - p_top.sum(-1, keepdim=True)).clamp_min(0)], dim=-1)
    q_b = torch.cat([q_top, (1 - q_top.sum(-1, keepdim=True)).clamp_min(0)], dim=-1)
    terms = torch.where(p_b > 0, p_b * (p_b.clamp_min(1e-30).log() - q_b.clamp_min(1e-30).log()), torch.zeros_like(p_b))
    return terms.sum(-1).mean() * temperature**2


def _kd_only(hidden, w, t_idx, t_logp, temperature=1.0, chunk_size=128, tail_bucket=True):
    return chunked_topk_kd_loss(
        hidden_states=hidden,
        lm_head_weight=w,
        input_ids=torch.zeros(hidden.shape[:2], dtype=torch.long),
        teacher_topk_indices=t_idx,
        teacher_topk_logprobs=t_logp,
        chunk_size=chunk_size,
        temperature=temperature,
        kl_weight=1.0,
        ce_weight=0.0,
        tail_bucket=tail_bucket,
    )[0]


def test_tail_bucket_kl_matches_hand_derived_value_at_unit_temperature() -> None:
    # Teacher p = [0.5, 0.3, 0.15, 0.05] -> cached top-2 = tokens {0, 1}, rest mass 0.2.
    # Student q = [0.4, 0.4, 0.1, 0.1]  -> q on {0, 1} = 0.4, 0.4, rest mass 0.2.
    expected = 0.5 * math.log(0.5 / 0.4) + 0.3 * math.log(0.3 / 0.4) + 0.2 * math.log(0.2 / 0.2)
    student_logits = torch.log(torch.tensor([0.4, 0.4, 0.1, 0.1]))
    hidden = torch.stack([student_logits, torch.zeros(4)]).unsqueeze(0)  # (1, 2, 4); only position 0 is scored
    t_idx = torch.tensor([[[0, 1], [0, 1]]], dtype=torch.int32)
    t_logp = torch.log(torch.tensor([[[0.5, 0.3], [0.5, 0.3]]]))

    loss = _kd_only(hidden, torch.eye(4), t_idx, t_logp)

    assert loss.item() == pytest.approx(expected, abs=1e-6)


def test_tail_bucket_kl_is_zero_with_zero_gradient_when_student_equals_teacher() -> None:
    torch.manual_seed(0)
    vocab, top_k = 50, 8
    teacher_logits = torch.randn(2, 6, vocab) * 3
    t_logp, t_idx = torch.topk(F.log_softmax(teacher_logits, dim=-1), k=top_k, dim=-1)
    hidden = teacher_logits.clone().requires_grad_(True)

    loss = _kd_only(hidden, torch.eye(vocab), t_idx.to(torch.int32), t_logp)
    loss.backward()

    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert hidden.grad.abs().max().item() < 1e-6


@pytest.mark.parametrize("temperature", [1.0, 2.0, 0.5])
def test_tail_bucket_kl_matches_exact_bucketed_kl_when_teacher_tail_is_uniform(temperature: float) -> None:
    torch.manual_seed(1)
    vocab, top_k = 40, 5
    teacher_logits = torch.full((1, 7, vocab), -2.0)  # flat tail -> uniform-tail estimate is exact
    head = torch.stack([torch.randperm(vocab)[:top_k] for _ in range(7)]).unsqueeze(0)
    teacher_logits.scatter_(-1, head, torch.randn(1, 7, top_k) + 3.0)
    t_logp, t_idx = torch.topk(F.log_softmax(teacher_logits, dim=-1), k=top_k, dim=-1)
    student_logits = torch.randn(1, 7, vocab) * 2

    loss = _kd_only(student_logits, torch.eye(vocab), t_idx.to(torch.int32), t_logp, temperature=temperature)
    ref = _bucketed_kl_reference(teacher_logits[:, :-1], student_logits[:, :-1], t_idx[:, :-1], temperature)

    assert loss.item() == pytest.approx(ref.item(), rel=1e-4, abs=1e-6)


def test_tail_bucket_kl_is_finite_when_topk_covers_whole_vocab_in_fp16() -> None:
    torch.manual_seed(2)
    vocab = 16
    teacher_logits = torch.randn(1, 5, vocab) * 4
    t_logp, t_idx = torch.topk(F.log_softmax(teacher_logits, dim=-1), k=vocab, dim=-1)
    t_logp16 = t_logp.to(torch.float16)  # rounding can push sum(exp) slightly above 1
    student_logits = torch.randn(1, 5, vocab).requires_grad_(True)

    loss = _kd_only(student_logits, torch.eye(vocab), t_idx.to(torch.int32), t_logp16)
    loss.backward()
    full_kl = F.kl_div(
        F.log_softmax(student_logits[:, :-1].detach(), -1), F.log_softmax(teacher_logits[:, :-1], -1),
        log_target=True, reduction="none",
    ).sum(-1).mean()

    assert torch.isfinite(loss) and torch.isfinite(student_logits.grad).all()
    assert loss.item() == pytest.approx(full_kl.item(), abs=2e-3)


def test_tail_bucket_kl_and_gradients_do_not_depend_on_chunk_size() -> None:
    torch.manual_seed(3)
    vocab, hidden_dim = 64, 16
    h1 = torch.randn(2, 11, hidden_dim, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w = torch.randn(vocab, hidden_dim)
    t_logp, t_idx = torch.topk(F.log_softmax(torch.randn(2, 11, vocab) * 2, -1), k=6, dim=-1)

    a = _kd_only(h1, w, t_idx.to(torch.int32), t_logp, temperature=1.5, chunk_size=3)
    b = _kd_only(h2, w, t_idx.to(torch.int32), t_logp, temperature=1.5, chunk_size=1000)
    a.backward()
    b.backward()

    assert torch.allclose(a, b, atol=1e-6)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-6)
