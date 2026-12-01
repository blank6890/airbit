"""Tests verifying chunked top-K KL + CE loss matches full-vocab reference math and gradients."""

import torch
import torch.nn.functional as F

from airbit.train.chunked_kl import chunked_topk_kd_loss


def test_chunked_kl_matches_unchunked_reference() -> None:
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
