"""Memory-efficient Chunked Top-K KL + Cross-Entropy distillation loss.

Computes KL divergence and next-token cross-entropy across sequence chunks without ever
materializing a full [batch, seq_len, vocab_size] logit tensor in VRAM.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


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
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute fused chunked top-K KL + next-token CE loss with O(chunk_size * V) memory."""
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

            # Re-normalize teacher probabilities over the cached top-K support at temperature T
            t_logp = F.log_softmax(t_logp_raw / temperature, dim=-1)
            t_probs = t_logp.exp()

            # Compute student full-vocab log_softmax on ONLY this small chunk, then gather top-K
            s_logp_full = F.log_softmax(logits / temperature, dim=-1)
            s_logp_topk = torch.gather(s_logp_full, dim=-1, index=idx_chunk)

            # KL(p || q) = sum_k p_k * (log p_k - log q_k), scaled by T^2
            kl_chunk = (t_probs * (t_logp - s_logp_topk)).sum() * (temperature * temperature)
            total_kl = total_kl + kl_chunk

    mean_kl = total_kl / total_tokens
    mean_ce = total_ce / total_tokens
    loss = kl_weight * mean_kl + ce_weight * mean_ce
    stats = {
        "loss": float(loss.detach().item()),
        "kl_loss": float(mean_kl.detach().item()),
        "ce_loss": float(mean_ce.detach().item()),
    }
    return loss, stats
