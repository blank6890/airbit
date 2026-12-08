"""Truncated SVD + LittleBit-2 Joint-ITQ orthogonal rotation + Dual-SVID initialization."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LittleBitInitResult:
    u_latent: torch.Tensor  # (out_features, rank) float32/storage
    v_latent: torch.Tensor  # (in_features, rank) float32/storage
    s_u_row: torch.Tensor  # (out_features,)
    s_v_row: torch.Tensor  # (in_features,)
    s_lat: torch.Tensor  # (rank,)
    rank: int
    rel_error_before_itq: float
    rel_error_after_itq: float
    spectral_energy_ratio: float


def _binary_sign(x: torch.Tensor) -> torch.Tensor:
    """Strict {-1, +1} sign mapping zeros to +1."""
    s = torch.sign(x)
    return torch.where(s == 0, torch.ones_like(s), s)


def _rank1_nonneg_factorization(abs_mat: torch.Tensor, iters: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute best rank-1 non-negative approximation |A| ≈ s_row @ s_lat^T via power iteration."""
    eps = 1e-12
    v = abs_mat.mean(dim=0)
    v_norm = v.norm()
    if v_norm < eps:
        return torch.ones(abs_mat.shape[0], device=abs_mat.device, dtype=abs_mat.dtype), torch.ones(
            abs_mat.shape[1], device=abs_mat.device, dtype=abs_mat.dtype
        )
    v = v / v_norm

    u = torch.empty(abs_mat.shape[0], device=abs_mat.device, dtype=abs_mat.dtype)
    sigma = torch.tensor(1.0, device=abs_mat.device, dtype=abs_mat.dtype)
    for _ in range(iters):
        u = abs_mat @ v
        u_norm = u.norm()
        if u_norm < eps:
            break
        u = u / u_norm
        v_next = abs_mat.T @ u
        sigma = v_next.norm()
        if sigma < eps:
            break
        v = v_next / sigma

    root_sigma = torch.sqrt(torch.clamp(sigma, min=eps))
    s_row = torch.clamp(u * root_sigma, min=1e-6)
    s_lat = torch.clamp(v * root_sigma, min=1e-6)
    return s_row, s_lat


def _joint_itq_rotation(
    u_tilde: torch.Tensor,
    v_tilde: torch.Tensor,
    iters: int = 50,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """LittleBit-2 Joint Iterative Quantization (Joint-ITQ).

    Finds an orthogonal matrix R (r x r) minimizing quantization distortion of
    Z = [U_tilde; V_tilde] against the binary hypercube:
        min_{R^T R = I, B in {-1, +1}} ||B - Z R||_F^2

    Because (U_tilde R)(V_tilde R)^T = U_tilde (R R^T) V_tilde^T = U_tilde V_tilde^T,
    R is absorbed offline with zero inference overhead.
    """
    r = u_tilde.shape[1]
    device = u_tilde.device
    z = torch.cat([u_tilde, v_tilde], dim=0)  # (d_out + d_in, r)

    # Row-normalize a copy for balanced hypercube alignment so outlier rows don't dominate R
    row_norms = z.norm(dim=1, keepdim=True).clamp_min(1e-8)
    z_normed = z / row_norms

    gen = torch.Generator(device="cpu").manual_seed(seed)
    rand_mat = torch.randn((r, r), generator=gen, dtype=torch.float32).to(device)
    rot, _ = torch.linalg.qr(rand_mat)

    for _ in range(iters):
        z_rot = z_normed @ rot
        b = _binary_sign(z_rot)
        # Orthogonal Procrustes: maximize tr(B^T Z R)
        # If B^T Z = P diag(S) Q^T, optimal R = Q P^T
        cross = b.T @ z_normed
        p, _, q_t = torch.linalg.svd(cross, full_matrices=False)
        rot = q_t.T @ p.T

    return u_tilde @ rot, v_tilde @ rot, rot


def _dual_svid_decompose(
    u_tilde: torch.Tensor,
    v_tilde: torch.Tensor,
    w_ref: torch.Tensor,
    svid_iters: int = 3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual Sign-Value-Independent Decomposition (Dual-SVID) with scale calibration.

    Decomposes U_tilde ≈ diag(s_u_row) B_u diag(s_u_lat)
               V_tilde ≈ diag(s_v_row) B_v diag(s_v_lat)
    and folds s_lat = s_u_lat * s_v_lat, then applies closed-form Frobenius calibration
    to minimize ||W - diag(s_u_row) B_u diag(s_lat) B_v^T diag(s_v_row)||_F^2.
    """
    b_u = _binary_sign(u_tilde)
    b_v = _binary_sign(v_tilde)

    s_u_row, s_u_lat = _rank1_nonneg_factorization(u_tilde.abs())
    s_v_row, s_v_lat = _rank1_nonneg_factorization(v_tilde.abs())
    s_lat = s_u_lat * s_v_lat

    # Alternating least-squares refinement of row/col scales (fast, closed-form, keeps B_u, B_v fixed)
    for _ in range(svid_iters):
        # Update s_u_row given B_u, s_lat, B_v, s_v_row:
        # W_hat[i, :] = s_u_row[i] * row_i, where M = B_u @ diag(s_lat) @ (B_v * s_v_row[:, None])^T
        v_scaled = b_v * s_v_row.unsqueeze(1)  # (d_in, r)
        # Avoid materializing full dense M if possible? For init of 1 layer on fp32, M is (d_out, d_in) ~ 64-256 MB.
        # Compute row dot products cleanly via two-step matmul:
        # num_u[i] = sum_j W[i, j] * M[i, j] = sum_k ((W @ v_scaled)[i, k] * s_lat[k] * b_u[i, k])
        wv = w_ref @ v_scaled  # (d_out, r)
        num_u = (wv * (b_u * s_lat.unsqueeze(0))).sum(dim=1)
        # den_u[i] = ||M[i, :]||^2 = sum_{k,l} (b_u[i,k] s_lat[k]) (V_s^T V_s)[k,l] (b_u[i,l] s_lat[l])
        gram_v = v_scaled.T @ v_scaled  # (r, r)
        u_lat = b_u * s_lat.unsqueeze(0)  # (d_out, r)
        den_u = ((u_lat @ gram_v) * u_lat).sum(dim=1).clamp_min(1e-10)
        s_u_row = num_u / den_u

        # Symmetric update for s_v_row:
        u_scaled = b_u * s_u_row.unsqueeze(1)  # (d_out, r)
        wu = w_ref.T @ u_scaled  # (d_in, r)
        num_v = (wu * (b_v * s_lat.unsqueeze(0))).sum(dim=1)
        gram_u = u_scaled.T @ u_scaled  # (r, r)
        v_lat = b_v * s_lat.unsqueeze(0)  # (d_in, r)
        den_v = ((v_lat @ gram_u) * v_lat).sum(dim=1).clamp_min(1e-10)
        s_v_row = num_v / den_v

        # Closed-form update for latent scale s_lat (r x r Hadamard Gram solve)
        v_scaled = b_v * s_v_row.unsqueeze(1)
        gram_uv = (u_scaled.T @ u_scaled) * (v_scaled.T @ v_scaled)  # (r, r)
        rhs = ((w_ref @ v_scaled) * u_scaled).sum(dim=0)  # (r,)
        ridge = 1e-6 * torch.trace(gram_uv).clamp_min(1.0) / gram_uv.shape[0]
        eye = torch.eye(gram_uv.shape[0], device=gram_uv.device, dtype=gram_uv.dtype)
        s_lat = torch.linalg.solve(gram_uv + ridge * eye, rhs)

    # Compute exact relative Frobenius reconstruction error without allocating dense W_hat:
    # ||W - W_hat||^2 = ||W||^2 - 2 <W, W_hat> + ||W_hat||^2
    u_eff = (b_u * s_u_row.unsqueeze(1)) * s_lat.unsqueeze(0)  # (d_out, r)
    v_eff = b_v * s_v_row.unsqueeze(1)  # (d_in, r)
    w_norm_sq = (w_ref * w_ref).sum()
    inner = ((w_ref @ v_eff) * u_eff).sum()
    w_hat_norm_sq = ((u_eff.T @ u_eff) * (v_eff.T @ v_eff)).sum()
    err_sq = torch.clamp(w_norm_sq - 2.0 * inner + w_hat_norm_sq, min=0.0)
    rel_err = torch.sqrt(err_sq / w_norm_sq.clamp_min(1e-12))
    return s_u_row, s_v_row, s_lat, rel_err


@torch.no_grad()
def initialize_littlebit_weights(
    weight: torch.Tensor,
    rank: int,
    use_itq: bool = True,
    itq_iters: int = 50,
    svid_iters: int = 3,
    seed: int = 42,
    act_importance: torch.Tensor | None = None,
) -> LittleBitInitResult:
    """Initialize a LittleBit-2 low-rank binary layer from a dense FP16/BF16/FP32 weight matrix.

    Runs in float32 on the weight's current device for numerical accuracy:
      1. Optional activation-importance column weighting: W_opt = W * diag(d) where d ~ sqrt(E[x^2])
      2. Truncated SVD: W_opt ≈ U_r diag(S_r) V_r^T
      3. Balanced latent factors: U_tilde = U_r S_r^{1/2}, V_tilde = V_r S_r^{1/2}
      4. (Optional, LittleBit-2) Joint-ITQ orthogonal rotation R aligning [U_tilde; V_tilde] to {-1,+1}^r
      5. Dual-SVID + alternating closed-form scale refinement, then absorb 1/d into s_v_row
    """
    w = weight.detach().to(torch.float32)
    out_features, in_features = w.shape
    rank = min(rank, out_features, in_features)

    d: torch.Tensor | None = None
    if act_importance is not None:
        imp = act_importance.detach()
        if imp.ndim != 1 or imp.shape[0] != in_features:
            raise ValueError(
                f"act_importance must have shape ({in_features},), got {tuple(imp.shape)}"
            )
        d = torch.sqrt(imp.to(device=w.device, dtype=torch.float32).clamp_min(1e-8))
        d = (d / d.mean().clamp_min(1e-8)).clamp(1e-2, 1e2)
        w_opt = w * d.unsqueeze(0)
    else:
        w_opt = w

    # Full thin SVD (or randomized svd_lowrank for large matrices where rank < 65% of min_dim)
    min_dim = min(out_features, in_features)
    if rank < int(0.65 * min_dim) and min_dim >= 1024:
        # Randomized SVD (Halko et al.) is ~15-30x faster than cuSOLVER full SVD on 7B-70B weights
        q = min(rank + 16, min_dim)
        u_r, s_r, v_r = torch.svd_lowrank(w_opt, q=q, niter=2)
        u_r = u_r[:, :rank]
        s_r = s_r[:rank]
        v_r = v_r[:, :rank]
        total_energy = (w_opt * w_opt).sum().clamp_min(1e-12)
        spectral_energy_ratio = float(((s_r * s_r).sum() / total_energy).clamp(0.0, 1.0).item())
    else:
        u_full, s_full, vh_full = torch.linalg.svd(w_opt, full_matrices=False)
        u_r = u_full[:, :rank]
        s_r = s_full[:rank]
        v_r = vh_full[:rank, :].T
        total_energy = (s_full * s_full).sum().clamp_min(1e-12)
        spectral_energy_ratio = float(((s_r * s_r).sum() / total_energy).item())

    root_s = torch.sqrt(torch.clamp(s_r, min=1e-12))
    u_tilde = u_r * root_s.unsqueeze(0)
    v_tilde = v_r * root_s.unsqueeze(0)

    # Measure baseline Dual-SVID error before Joint-ITQ
    s_u_base, s_v_base, s_lat_base, err_before = _dual_svid_decompose(
        u_tilde, v_tilde, w_opt, svid_iters=svid_iters
    )

    if use_itq and itq_iters > 0:
        u_rot, v_rot, _ = _joint_itq_rotation(u_tilde, v_tilde, iters=itq_iters, seed=seed)
        s_u_rot, s_v_rot, s_lat_rot, err_after = _dual_svid_decompose(
            u_rot, v_rot, w_opt, svid_iters=svid_iters
        )
        # Keep the rotated initialization whenever it improves or matches reconstruction error
        if err_after <= err_before:
            u_final, v_final = u_rot, v_rot
            s_u_row, s_v_row, s_lat = s_u_rot, s_v_rot, s_lat_rot
            final_err = float(err_after.item())
        else:
            u_final, v_final = u_tilde, v_tilde
            s_u_row, s_v_row, s_lat = s_u_base, s_v_base, s_lat_base
            final_err = float(err_before.item())
    else:
        u_final, v_final = u_tilde, v_tilde
        s_u_row, s_v_row, s_lat = s_u_base, s_v_base, s_lat_base
        final_err = float(err_before.item())

    # Absorb inverse channel scaling 1/d into input column scale s_v_row (zero inference overhead)
    if d is not None:
        s_v_row = s_v_row / d

    # Normalize latent shadow tensors to unit scale around {-1, +1} for stable SmoothSign QAT
    u_scale = u_final.abs().mean().clamp_min(1e-6)
    v_scale = v_final.abs().mean().clamp_min(1e-6)
    u_latent = (u_final / u_scale).contiguous()
    v_latent = (v_final / v_scale).contiguous()

    return LittleBitInitResult(
        u_latent=u_latent,
        v_latent=v_latent,
        s_u_row=s_u_row.contiguous(),
        s_v_row=s_v_row.contiguous(),
        s_lat=s_lat.contiguous(),
        rank=rank,
        rel_error_before_itq=float(err_before.item()),
        rel_error_after_itq=final_err,
        spectral_energy_ratio=spectral_energy_ratio,
    )
