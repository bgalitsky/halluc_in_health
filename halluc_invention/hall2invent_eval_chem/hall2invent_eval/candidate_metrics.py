"""Candidate- and repair-level metrics of Section 13.3 (Eqs. 13-21).

Rules from the paper: unknown outcomes are not passes; all denominators and missing-result
counts are reported; a fraction with an empty denominator is undefined (None), not zero.
"""
from __future__ import annotations

from statistics import mean, median
from typing import Optional

import numpy as np

from .fca import PASS, all_hard_pass


def _frac(num, den) -> Optional[float]:
    return None if den == 0 else num / den


def csr(cands) -> dict:
    """Eq. (13) Constraint Satisfaction Rate; failed or unresolved checks stay in |C|."""
    F = [all_hard_pass(c["hard"]) if c.get("hard") else 0 for c in cands]
    return {"CSR": _frac(sum(F), len(F)), "n": len(F),
            "n_unresolved": sum(1 for c in cands if "unknown" in (c.get("hard") or {}).values())}


def computational_novelty(cands) -> dict:
    """Eq. (14): mean and empirical CDF of N_FCA over C_N, with median, IQR and coverage."""
    v = sorted(float(c["novelty"]) for c in cands if c.get("novelty") is not None)
    if not v:
        return {"CN": None, "coverage": _frac(0, len(cands)), "n": 0}
    q1, q3 = np.quantile(v, [0.25, 0.75])
    return {"CN": mean(v), "median": median(v), "IQR": float(q3 - q1), "n": len(v),
            "coverage": len(v) / len(cands),
            "ecdf": lambda x: sum(1 for t in v if t <= x) / len(v)}


def false_novelty(cands) -> dict:
    """Eq. (15): FNR over the audited subset C_A of C_new, and AuditCoverage = |C_A|/|C_new|."""
    new = [c for c in cands if c.get("initially_novel")]
    aud = [c for c in new if c.get("audit_completed")]
    E = sum(bool(c.get("audit_equivalent")) for c in aud)
    cov = _frac(len(aud), len(new))
    return {"FNR": _frac(E, len(aud)), "AuditCoverage": cov, "n_new": len(new), "n_audited": len(aud),
            "note": None if cov == 1 else "audited-subset estimate (incomplete audit)"}


def core_preservation(repairs) -> dict:
    """Eq. (16): K_a = 1 only if an output is returned and the pre-repair core is retained."""
    K = []
    for a in repairs:
        core = set(a["pre_core"])
        outs = a.get("outputs") or []
        K.append(int(bool(outs) and all(core <= set(o["attrs"]) for o in outs[:1])))
    return {"CPR": _frac(sum(K), len(K)), "n": len(K)}


def residual_repair_success(repairs) -> dict:
    """Eq. (17): over initially failing incremental candidates, success iff some returned output
    keeps the core, edits only the residual, passes every hard constraint and the target."""
    I = [a for a in repairs if a.get("initially_failing")]
    ok = 0
    for a in I:
        core = set(a["pre_core"])
        ok += any(core <= set(o["attrs"]) and o.get("F") == 1 and o.get("target") == PASS
                  for o in a.get("outputs") or [])
    return {"RRS": _frac(ok, len(I)), "n": len(I)}


def abductive_support(cands) -> dict:
    """Eq. (18): entailment and consistency must both be affirmative; unknown counts zero."""
    new = [c for c in cands if c.get("initially_novel")]
    return {"ASR": _frac(sum(c.get("abductive_support") is True for c in new), len(new)), "n": len(new),
            "n_unknown": sum(c.get("abductive_support") is None for c in new)}


def validation_burden(cands) -> dict:
    """Eq. (19): component-wise means over C; never added across units."""
    out = {}
    for j in ("h", "s", "c", "v", "u"):
        vals = [c["burden"][j] for c in cands if c.get("burden") and c["burden"].get(j) is not None]
        out[f"VB_{j}"] = mean(vals) if vals else None
        out[f"VB_{j}_median"] = median(vals) if vals else None
        out[f"VB_{j}_p90"] = float(np.quantile(vals, 0.9)) if vals else None
        out[f"VB_{j}_coverage"] = _frac(len(vals), len(cands))
    return out


def brier(p, y) -> Optional[float]:
    """Eq. (20), equal weight per candidate."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    return None if len(p) == 0 else float(np.mean((p - y) ** 2))


def ece(p, y, bins=10) -> Optional[float]:
    """Eq. (20): prespecified equal-width bins on [0,1]; empty bins contribute zero."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0:
        return None
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return float(tot)


def expert_utility(cands) -> dict:
    """Eq. (21): candidate-weighted mean of (u - 1)/(L - 1) over each candidate's raters."""
    rated = [c for c in cands if c.get("utility")]
    if not rated:
        return {"U": None, "rating_coverage": _frac(0, len(cands))}
    per = []
    for c in rated:
        L = int(c.get("utility_L", 5))
        if L < 2 or any(not 1 <= u <= L for u in c["utility"]):
            raise ValueError(f"invalid utility ratings for {c['candidate_id']}")
        per.append(mean((u - 1) / (L - 1) for u in c["utility"]))
    return {"U": mean(per), "n_rated": len(rated), "rating_coverage": len(rated) / len(cands)}


def all_candidate_metrics(cands, repairs) -> dict:
    """Flat dict; every count is prefixed with its metric so denominators stay distinguishable."""
    out = {}

    keep_as_is = {"AuditCoverage"}

    def add(prefix, d):
        for k, v in d.items():
            if k == "ecdf":
                continue
            out[k if k.startswith(prefix) or k in keep_as_is else f"{prefix}_{k}"] = v

    add("CSR", csr(cands))
    add("CN", computational_novelty(cands))
    add("FNR", false_novelty(cands))
    add("CPR", core_preservation(repairs))
    add("RRS", residual_repair_success(repairs))
    add("ASR", abductive_support(cands))
    out.update(validation_burden(cands))
    pr = [(c["p_fail"], c["y_fail"]) for c in cands if c.get("p_fail") is not None and c.get("y_fail") is not None]
    if pr:
        p, y = zip(*pr)
        out.update(Brier=brier(p, y), ECE=ece(p, y), calibration_n=len(pr))
    add("U", expert_utility(cands))
    return out
