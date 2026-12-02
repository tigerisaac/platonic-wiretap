"""Closed-form cross-model key maps (Plato's Key) and the null controls every result must beat.

Convention: activations are row-major, Z_A: (N, d_A), Z_B: (N, d_B), paired by row.
Map:  z_B_hat = mu_B + s * R (z_A - mu_A),  R = U V^T  from  svd(Z_B_c^T Z_A_c) = U S V^T,
      s = ||Z_B_c||_F / ||Z_A_c||_F  (matches the recipient's spread; see note in README).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class AlignMap:
    mu_A: torch.Tensor  # (d_A,)
    mu_B: torch.Tensor  # (d_B,)
    R: torch.Tensor  # (d_B, d_A) or (k, k) when PCA-truncated
    s: float
    P_A: torch.Tensor | None = None  # (d_A, k) donor PCA basis
    P_B: torch.Tensor | None = None  # (d_B, k) recipient PCA basis

    def __call__(self, z_A: torch.Tensor) -> torch.Tensor:
        x = z_A.float() - self.mu_A
        if self.P_A is not None:
            x = x @ self.P_A
        y = self.s * (x @ self.R.T)
        if self.P_B is not None:
            y = y @ self.P_B.T  # components outside the top-k stay at the training mean
        return self.mu_B + y

    def with_R(self, R: torch.Tensor) -> "AlignMap":
        return AlignMap(self.mu_A, self.mu_B, R, self.s, self.P_A, self.P_B)


def _top_k_basis(Xc: torch.Tensor, k: int) -> torch.Tensor:
    _, _, Vt = torch.linalg.svd(Xc, full_matrices=False)
    return Vt[:k].T.contiguous()


def fit_procrustes(Z_A: torch.Tensor, Z_B: torch.Tensor, k: int | None = None, scale: bool = True) -> AlignMap:
    if Z_A.shape[0] != Z_B.shape[0]:
        raise ValueError("Z_A and Z_B must be paired row-for-row")
    Z_A, Z_B = Z_A.detach().float().cpu(), Z_B.detach().float().cpu()
    mu_A, mu_B = Z_A.mean(0), Z_B.mean(0)
    X_A, X_B = Z_A - mu_A, Z_B - mu_B
    P_A = P_B = None
    if k is not None:
        k = min(k, X_A.shape[0], X_A.shape[1], X_B.shape[1])
        P_A, P_B = _top_k_basis(X_A, k), _top_k_basis(X_B, k)
        X_A, X_B = X_A @ P_A, X_B @ P_B
    U, _, Vt = torch.linalg.svd(X_B.T @ X_A, full_matrices=False)
    s = (X_B.norm() / X_A.norm()).item() if scale else 1.0
    return AlignMap(mu_A, mu_B, U @ Vt, s, P_A, P_B)


def random_semi_orthogonal(rows: int, cols: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    M = torch.randn(max(rows, cols), min(rows, cols), generator=g)
    Q, Rq = torch.linalg.qr(M)
    Q = Q * torch.sign(torch.diagonal(Rq))  # Haar-uniform
    return Q if rows >= cols else Q.T


def random_rotation_control(fitted: AlignMap, seed: int) -> AlignMap:
    """Same means, scale and PCA bases as the real map, random rotation."""
    return fitted.with_R(random_semi_orthogonal(*fitted.R.shape, seed=seed))


def shuffled_procrustes_control(Z_A: torch.Tensor, Z_B: torch.Tensor, seed: int, k: int | None = None) -> AlignMap:
    """PRISM-style null: break the donor/recipient pairing before the SVD."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(Z_A.shape[0], generator=g)
    return fit_procrustes(Z_A[perm], Z_B, k=k)


@torch.no_grad()
def alignment_diagnostics(m: AlignMap, Z_A: torch.Tensor, Z_B: torch.Tensor) -> dict:
    """Geometry-only fit quality on held-out pairs: centered cosine and nearest-neighbour retrieval."""
    pred = m(Z_A) - m.mu_B
    true = Z_B.float() - m.mu_B
    cos = torch.nn.functional.cosine_similarity(pred, true, dim=1)
    sims = torch.nn.functional.normalize(pred, dim=1) @ torch.nn.functional.normalize(true, dim=1).T
    top1 = (sims.argmax(1) == torch.arange(len(pred))).float().mean().item()
    rel_err = ((pred - true).norm() / true.norm()).item()
    return {"mean_cos": cos.mean().item(), "nn_top1": top1, "rel_err": rel_err, "n": len(pred)}
