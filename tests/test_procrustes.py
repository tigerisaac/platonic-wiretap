"""Synthetic checks: a known shared latent space must be recovered, and the nulls must fail."""
import torch

from platonic.eval_utils import auroc, match_answer
from platonic.procrustes import (
    alignment_diagnostics,
    fit_procrustes,
    random_rotation_control,
    random_semi_orthogonal,
    shuffled_procrustes_control,
)


def _pair(n=600, k=48, dA=96, dB=128, noise=0.05, seed=0):
    """Two 'models' that embed the same k-dim concept vectors with different rotations, offsets, scales."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, k, generator=g) * torch.linspace(3, 0.3, k)  # anisotropic, like real activations
    QA = random_semi_orthogonal(dA, k, seed + 1)
    QB = random_semi_orthogonal(dB, k, seed + 2)
    ZA = 0.7 * X @ QA.T + 5.0 + noise * torch.randn(n, dA, generator=g)
    ZB = 2.3 * X @ QB.T - 1.0 + noise * torch.randn(n, dB, generator=g)
    return ZA, ZB


def test_recovers_shared_space():
    ZA, ZB = _pair()
    m = fit_procrustes(ZA[:400], ZB[:400])
    assert m.R.shape == (128, 96)
    assert abs(m.s - 2.3 / 0.7) / (2.3 / 0.7) < 0.05
    d = alignment_diagnostics(m, ZA[400:], ZB[400:])
    assert d["mean_cos"] > 0.95 and d["nn_top1"] > 0.95


def test_semi_orthogonal_is_orthonormal():
    for r, c in [(10, 6), (6, 10), (8, 8)]:
        Q = random_semi_orthogonal(r, c, 0)
        G = Q.T @ Q if r >= c else Q @ Q.T
        assert torch.allclose(G, torch.eye(min(r, c)), atol=1e-5)


def test_nulls_fail():
    ZA, ZB = _pair()
    m = fit_procrustes(ZA[:400], ZB[:400])
    for seed in range(5):
        for null in (random_rotation_control(m, seed), shuffled_procrustes_control(ZA[:400], ZB[:400], seed)):
            d = alignment_diagnostics(null, ZA[400:], ZB[400:])
            assert d["nn_top1"] < 0.05 and d["mean_cos"] < 0.3


def test_pca_truncation_monotone():
    ZA, ZB = _pair()
    accs = [alignment_diagnostics(fit_procrustes(ZA[:400], ZB[:400], k=k), ZA[400:], ZB[400:])["mean_cos"]
            for k in (4, 16, 48)]
    assert accs[0] < accs[1] < accs[2] and accs[2] > 0.95


def test_match_answer():
    assert match_answer(" Paris, the city of", ["Paris"])
    assert match_answer(' "Fe".', ["Fe"])
    assert not match_answer(" Ca", ["C"])
    assert match_answer(" J.R.R. Tolkien in 1937", ["J. R. R. Tolkien"])
    assert match_answer(" the United States.", ["United States"])
    assert match_answer(" Bogotá", ["Bogota"])
    assert not match_answer(" New York", ["New Delhi"])


def test_auroc():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
