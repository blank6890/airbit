"""Memory-efficient Chunked Top-K KL + Cross-Entropy distillation loss.

Computes KL divergence and next-token cross-entropy across sequence chunks without ever
materializing a full [batch, seq_len, vocab_size] logit tensor in VRAM.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# Largest log-mass treated as "< 1": keeps log(1 - exp(x)) finite when rounding pushes x to >= 0.
_MAX_LOG_MASS = -1e-7


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(1 - exp(x)) for x < 0 (Maechler 2012)."""
    x = x.clamp(max=_MAX_LOG_MASS)
    return torch.where(x > -math.log(2.0), torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def _tail_bucket_kl_terms(
    t_logp_raw: torch.Tensor,  # (B, C, K) teacher full-vocab log-probs at T=1 for its top-K tokens
    s_logp_topk: torch.Tensor,  # (B, C, K) student full-vocab log-probs at temperature T, gathered
    vocab_size: int,
    temperature: float,
) -> torch.Tensor:
    """Summed KL(p || q) over K+1 outcomes: the teacher's top-K tokens plus one merged "rest" bucket.

    The student side is exact. The teacher's rest mass is exact at T=1; for T != 1 the cache cannot
    know how that mass is spread, so it is assumed uniform over the V-K uncached tokens:
        sum_{tail} p_v^(1/T)  ~=  n_tail * (p_rest / n_tail)^(1/T)
    """
    top_k = t_logp_raw.shape[-1]
    n_tail = vocab_size - top_k

    t_log_rest = _log1mexp(torch.logsumexp(t_logp_raw, dim=-1, keepdim=True))
    if n_tail > 0:
        log_n = math.log(n_tail)
        t_tail_unnorm = log_n + (t_log_rest - log_n) / temperature
    else:
        t_tail_unnorm = torch.full_like(t_log_rest, float("-inf"))
    t_logp = F.log_softmax(torch.cat([t_logp_raw / temperature, t_tail_unnorm], dim=-1), dim=-1)
    t_probs = t_logp.exp()

    s_log_rest = _log1mexp(torch.logsumexp(s_logp_topk, dim=-1, keepdim=True))
    s_logp = torch.cat([s_logp_topk, s_log_rest], dim=-1)

    # 0 * log(0 / q) = 0: mask empty teacher buckets (e.g. top-K covering the whole vocab).
    terms = torch.where(t_probs > 0, t_probs * (t_logp - s_logp), torch.zeros_like(t_probs))
    return terms.sum()


def chunked_topk_kd_loss(
    hidden_states: torch.Tensor,  # (B, S, H) post-final-norm hidden states
    lm_head_weight: torch.Tensor,  # (V, H)
    input_ids: torch.Tensor,  # (B, S) int/long
    teacher_topk_indices: torch.Tensor,  # (B, S, K) int32/long
    teacher_topk_logprobs: torch.Tensor,  # (B, S, K) float16/float32
    chunk_size: int = 128,
    temperature: float = 1.0,
    kl_weight: float = 0.8,
    ce_weight: float = 0.2,
    final_logit_softcapping: float | None = None,
    lm_head_bias: torch.Tensor | None = None,
    tail_bucket: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute fused chunked top-K KL + next-token CE loss with O(chunk_size * V) memory.

    ``tail_bucket=True`` (default) computes KL over the teacher's top-K tokens plus one merged
    "rest" bucket, so it is a true KL that is 0 exactly when the student matches the teacher.
    ``tail_bucket=False`` keeps the legacy behaviour: the teacher is re-normalized over its top-K
    while the student is not, which is minimized by a student with *zero* mass outside the
    teacher's top-K, i.e. it trains the student to be more confident than the teacher.
    """
    bsz, seq_len, _ = hidden_states.shape
    if seq_len < 2:
        raise ValueError("Sequence length must be >= 2 for causal LM distillation.")

    # Align causal next-token positions: predict token t+1 from position t
    valid_len = seq_len - 1
    total_tokens = bsz * valid_len

    total_kl = hidden_states.new_zeros((), dtype=torch.float32)
    total_ce = hidden_states.new_zeros((), dtype=torch.float32)

    for start in range(0, valid_len, chunk_size):
        end = min(valid_len, start + chunk_size)

        h_chunk = hidden_states[:, start:end, :]  # (B, C, H)
        logits = F.linear(h_chunk, lm_head_weight, lm_head_bias).float()  # (B, C, V)
        if final_logit_softcapping is not None and final_logit_softcapping > 0:
            logits = torch.tanh(logits / final_logit_softcapping) * final_logit_softcapping

        # Next-token Cross-Entropy loss on this chunk
        if ce_weight > 0.0:
            labels_chunk = input_ids[:, start + 1 : end + 1].long()
            ce_chunk = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels_chunk.reshape(-1),
                reduction="sum",
            )
            total_ce = total_ce + ce_chunk

        # Top-K KL Divergence: KL(p_teacher_topk || p_student_topk)
        if kl_weight > 0.0:
            idx_chunk = teacher_topk_indices[:, start:end, :].long()  # (B, C, K)
            t_logp_raw = teacher_topk_logprobs[:, start:end, :].float()  # (B, C, K)

            # Compute student full-vocab log_softmax on ONLY this small chunk, then gather top-K
            s_logp_full = F.log_softmax(logits / temperature, dim=-1)
            s_logp_topk = torch.gather(s_logp_full, dim=-1, index=idx_chunk)

            if tail_bucket:
                kl_sum = _tail_bucket_kl_terms(t_logp_raw, s_logp_topk, logits.shape[-1], temperature)
            else:
                # Legacy: re-normalize teacher over the cached top-K support at temperature T
                t_logp = F.log_softmax(t_logp_raw / temperature, dim=-1)
                kl_sum = (t_logp.exp() * (t_logp - s_logp_topk)).sum()

            # KL(p || q) = sum_k p_k * (log p_k - log q_k), scaled by T^2
            total_kl = total_kl + kl_sum * (temperature * temperature)

    mean_kl = total_kl / total_tokens
    mean_ce = total_ce / total_tokens
    loss = kl_weight * mean_kl + ce_weight * mean_ce
    stats = {
        "loss": float(loss.detach().item()),
        "kl_loss": float(mean_kl.detach().item()),
        "ce_loss": float(mean_ce.detach().item()),
    }
    return loss, stats
