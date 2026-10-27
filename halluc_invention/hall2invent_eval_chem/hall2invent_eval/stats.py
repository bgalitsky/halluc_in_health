"""Inference of Section 14.6.

* Question-cluster percentile bootstrap, B = 10,000, seed 72941. Whole question blocks are
  resampled with all their candidates/assertions/characters; ratio endpoints are recomputed
  as ratio-of-sums in every replicate, so conditional denominators (e.g. N_H) are recomputed
  automatically when resampling all active questions (the paper's first option). The second
  option resamples the eligible blocks only (population="eligible").
* Paired randomization test: within-question swap of the two method labels (each question's
  entire block, probability 1/2), Monte Carlo B = 100,000, two-sided,
  p = (b + 1) / (B + 1), statistic = difference of the endpoint estimates.
* Holm step-down over an explicitly declared family; unadjusted and adjusted p are both kept.
* Reasoning-error share with a question-block bootstrap (Section 14.2).
"""
from __future__ import annotations

import numpy as np

BOOT_SEED = 72941
PERM_SEED = 4242


def _ratio_rows(W, num, den):
    n, d = W @ num, W @ den
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, n / d, np.nan)


def _weights(n_units, B, rng, chunk=2000):
    for start in range(0, B, chunk):
        b = min(chunk, B - start)
        yield rng.multinomial(n_units, np.full(n_units, 1.0 / n_units), size=b).astype(float)


def bootstrap_ratio(num, den, B=10_000, seed=BOOT_SEED, mask=None, alpha=0.05) -> dict:
    """Percentile CI for one configuration's ratio-of-sums endpoint."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if mask is not None:
        num, den = num[mask], den[mask]
    est = num.sum() / den.sum() if den.sum() else np.nan
    rng = np.random.default_rng(seed)
    reps = np.concatenate([_ratio_rows(W, num, den) for W in _weights(len(num), B, rng)])
    reps = reps[~np.isnan(reps)]
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2]) if len(reps) else (np.nan, np.nan)
    return {"estimate": float(est), "ci_low": float(lo), "ci_high": float(hi),
            "B_effective": int(len(reps)), "clusters": int(len(num)), "seed": seed}


def bootstrap_paired_diff(numA, denA, numB, denB, B=10_000, seed=BOOT_SEED, mask=None, alpha=0.05) -> dict:
    """Percentile CI for estimate(A) - estimate(B) with the SAME resampled question blocks."""
    a = [np.asarray(x, float) for x in (numA, denA, numB, denB)]
    if mask is not None:
        a = [x[mask] for x in a]
    nA, dA, nB, dB = a
    est = nA.sum() / dA.sum() - nB.sum() / dB.sum()
    rng = np.random.default_rng(seed)
    reps = []
    for W in _weights(len(nA), B, rng):
        reps.append(_ratio_rows(W, nA, dA) - _ratio_rows(W, nB, dB))
    reps = np.concatenate(reps)
    reps = reps[~np.isnan(reps)]
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(est), "ci_low": float(lo), "ci_high": float(hi), "B_effective": int(len(reps)),
            "clusters": int(len(nA)), "seed": seed}


def randomization_test(numA, denA, numB, denB, B=100_000, seed=PERM_SEED, mask=None, chunk=5000) -> dict:
    """Monte Carlo paired randomization: swap A/B blocks within each question with prob. 1/2."""
    a = [np.asarray(x, float) for x in (numA, denA, numB, denB)]
    if mask is not None:
        a = [x[mask] for x in a]
    nA, dA, nB, dB = a
    obs = nA.sum() / dA.sum() - nB.sum() / dB.sum()
    rng = np.random.default_rng(seed)
    extreme = done = 0
    while done < B:
        b = min(chunk, B - done)
        s = rng.integers(0, 2, size=(b, len(nA))).astype(float)      # 1 = swapped
        t = 1.0 - s
        with np.errstate(invalid="ignore", divide="ignore"):
            rA = (t @ nA + s @ nB) / (t @ dA + s @ dB)
            rB = (t @ nB + s @ nA) / (t @ dB + s @ dA)
        d = np.abs(rA - rB)
        extreme += int(np.sum(np.nan_to_num(d, nan=np.inf) >= abs(obs) - 1e-12))   # undefined counts as extreme
        done += b
    return {"diff": float(obs), "p": (extreme + 1) / (B + 1), "extreme_count": extreme, "B": B,
            "p_floor": 1 / (B + 1), "seed": seed, "test": "paired within-question label swap, two-sided"}


def holm(pvals: dict) -> dict:
    """Holm step-down; adjusted p-values are monotone in the raw ordering."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for k, (name, p) in enumerate(items):
        run = max(run, min(1.0, (m - k) * p))
        out[name] = run
    return out


def cluster_share(num_by_q, den_by_q, B=10_000, seed=BOOT_SEED) -> dict:
    """E.g. reasoning-error share 556/842 with question-block bootstrap (Section 14.2)."""
    return bootstrap_ratio(num_by_q, den_by_q, B=B, seed=seed)


def binomial_halfwidth(p: float, n: int, z: float = 1.959964) -> float:
    """Wald half-width for a proportion of n independent question-level indicators.
    A question-cluster percentile bootstrap of a per-question binary endpoint reproduces this
    up to Monte Carlo and small-sample error; it cannot be materially narrower."""
    return z * (p * (1 - p) / n) ** 0.5
