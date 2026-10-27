"""Matched ablations and the 2x2 factorial of Section 14.8 / protocol OSF-INV-2026-B.

Factors: core preservation (CP) x counter-abduction (CA). Each question contributes one binary
outcome per cell (e.g. HIY or repair success), so all contrasts are within-question and the
question is the resampling unit.

    main effect CP   = mean over CA levels of [y(CP=1) - y(CP=0)]
    main effect CA   = mean over CP levels of [y(CA=1) - y(CA=0)]
    interaction      = [y(1,1) - y(0,1)] - [y(1,0) - y(0,0)]
    local effects    = full minus each one-factor-off cell (do not establish additivity)

Power: the protocol's target (power 0.80, alpha 0.01, MDE 0.05) depends on the paired
discordance rate psi, which the protocol does not state; required_n() makes that explicit.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np

CELLS = ("full", "no_cp", "no_ca", "neither")   # (CP,CA) = (1,1), (0,1), (1,0), (0,0)


def contrasts(Y: dict) -> dict:
    """Y[cell] = per-question 0/1 array (same question order in every cell)."""
    y = {k: np.asarray(v, float) for k, v in Y.items()}
    m = {k: v.mean() for k, v in y.items()}
    return {
        "main_CP": ((m["full"] - m["no_cp"]) + (m["no_ca"] - m["neither"])) / 2,
        "main_CA": ((m["full"] - m["no_ca"]) + (m["no_cp"] - m["neither"])) / 2,
        "interaction": (m["full"] - m["no_cp"]) - (m["no_ca"] - m["neither"]),
        "local_CP": m["full"] - m["no_cp"],
        "local_CA": m["full"] - m["no_ca"],
        **{f"mean_{k}": v for k, v in m.items()},
    }


def bootstrap_contrasts(Y: dict, B=10_000, seed=72941) -> dict:
    y = {k: np.asarray(v, float) for k, v in Y.items()}
    n = len(next(iter(y.values())))
    if any(len(v) != n for v in y.values()):
        raise ValueError("all factorial cells must cover the same questions")
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n, np.full(n, 1 / n), size=B) / n
    M = {k: W @ v for k, v in y.items()}
    reps = {
        "main_CP": ((M["full"] - M["no_cp"]) + (M["no_ca"] - M["neither"])) / 2,
        "main_CA": ((M["full"] - M["no_ca"]) + (M["no_cp"] - M["neither"])) / 2,
        "interaction": (M["full"] - M["no_cp"]) - (M["no_ca"] - M["neither"]),
        "local_CP": M["full"] - M["no_cp"],
        "local_CA": M["full"] - M["no_ca"],
    }
    est = contrasts(Y)
    return {k: {"estimate": float(est[k]), "ci_low": float(np.quantile(v, .025)),
                "ci_high": float(np.quantile(v, .975))} for k, v in reps.items()}


def required_n(delta=0.05, psi=0.15, alpha=0.01, power=0.80) -> int:
    """Questions needed for a paired binary contrast (Connor 1987, McNemar-type), given the
    discordance rate psi = P(outcomes differ between arms). Requires psi >= delta."""
    if psi < delta:
        raise ValueError("discordance must be at least the effect size")
    z = NormalDist().inv_cdf
    za, zb = z(1 - alpha / 2), z(power)
    n = (za * psi ** 0.5 + zb * (psi - delta ** 2) ** 0.5) ** 2 / delta ** 2
    return int(np.ceil(n))


def power_table(n_available=(642, 850), delta=0.05, alpha=0.01, psis=(0.05, 0.10, 0.15, 0.20, 0.30, 0.40)) -> list[dict]:
    rows = []
    for psi in psis:
        n = required_n(delta, psi, alpha)
        rows.append({"discordance_psi": psi, "required_questions": n,
                     **{f"adequate_at_{k}": n <= k for k in n_available}})
    return rows
