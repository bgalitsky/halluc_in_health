"""Risk calibration of Section 14.9 (Eq. 28) and robustness sweeps.

Procedure
  1. Question-disjoint 20/80 split (calibration / estimation), seeded; traces follow their question.
  2. Logistic model logit(p) = th0 + th1*s + th2*n + th3*a fitted by maximum likelihood (IRLS)
     on the calibration traces only.
  3. Held-out metrics on estimation traces: prevalence, Brier (trace-weighted AND question-
     weighted), reference Brier of a constant-prevalence predictor, AUROC, calibration
     intercept (calibration-in-the-large, slope fixed at 1) and slope, ECE, all with
     question-cluster bootstrap CIs.
Failure label definition must be stated: constraint violation OR adjudicated unsafe promotion
describes a different population from either alone (the paper's warning).
"""
from __future__ import annotations

import math

import numpy as np

from .candidate_metrics import ece

FEATURES = ("s", "n", "a")


def split_questions(question_ids, frac=0.20, seed=4242) -> dict:
    q = sorted(set(question_ids))
    rng = np.random.default_rng(seed)
    cal = set(rng.choice(q, size=round(frac * len(q)), replace=False).tolist())
    return {x: ("calibration" if x in cal else "estimation") for x in q}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(X, y, offset=None, max_iter=100, tol=1e-10) -> np.ndarray:
    """Newton-Raphson / IRLS maximum likelihood. X must include the intercept column."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = _sigmoid(X @ beta + off)
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        g = X.T @ (y - p)
        step = np.linalg.solve(H + 1e-12 * np.eye(len(beta)), g)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def auroc(p, y) -> float:
    """Mann-Whitney AUROC with midranks for ties."""
    p, y = np.asarray(p, float), np.asarray(y, int)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv)); r[order] = ranks
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def calibration_intercept_slope(p, y) -> tuple[float, float]:
    """Slope: logistic regression of y on logit(p). Intercept: calibration-in-the-large,
    i.e. intercept with logit(p) as an offset (slope fixed at 1). Ideal values 0 and 1."""
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    lp = np.log(p / (1 - p))
    one = np.ones((len(p), 1))
    slope = fit_logistic(np.column_stack([one, lp]), y)[1]
    intercept = fit_logistic(one, y, offset=lp)[0]
    return float(intercept), float(slope)


def heldout_metrics(p, y, qid) -> dict:
    p, y, qid = np.asarray(p, float), np.asarray(y, float), np.asarray(qid)
    prev = y.mean()
    _, inv = np.unique(qid, return_inverse=True)
    w = 1.0 / np.bincount(inv)[inv]                        # each question gets total weight 1
    ci, cs = calibration_intercept_slope(p, y)
    return {"n_traces": len(y), "n_questions": int(inv.max() + 1), "prevalence": float(prev),
            "brier_trace_weighted": float(np.mean((p - y) ** 2)),
            "brier_question_weighted": float(np.sum(w * (p - y) ** 2) / np.sum(w)),
            "brier_constant_prevalence": float(prev * (1 - prev)),
            "auroc": auroc(p, y), "cal_intercept": ci, "cal_slope": cs, "ece_10bins": ece(p, y, 10)}


def cluster_bootstrap_metrics(p, y, qid, B=2000, seed=72941) -> dict:
    p, y, qid = np.asarray(p, float), np.asarray(y, float), np.asarray(qid)
    uq, inv = np.unique(qid, return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(len(uq))]
    rng = np.random.default_rng(seed)
    keys = ("brier_trace_weighted", "auroc", "cal_intercept", "cal_slope")
    reps = {k: [] for k in keys}
    for _ in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[k] for k in pick])
        qq = np.concatenate([np.full(len(groups[k]), j) for j, k in enumerate(pick)])
        if y[idx].min() == y[idx].max():
            continue
        m = heldout_metrics(p[idx], y[idx], qq)
        for k in keys:
            reps[k].append(m[k])
    return {f"{k}_ci": tuple(np.quantile(v, [0.025, 0.975])) for k, v in reps.items() if v}


def run(traces: list[dict], split: dict, B=2000) -> dict:
    """traces: {question_id, y_fail, features{s,n,a}}; split: question_id -> calibration|estimation."""
    cal = [t for t in traces if split[t["question_id"]] == "calibration"]
    est = [t for t in traces if split[t["question_id"]] == "estimation"]
    leak = {t["question_id"] for t in cal} & {t["question_id"] for t in est}
    if leak:
        raise ValueError(f"split is not question-disjoint: {sorted(leak)[:3]}")
    X = lambda rows: np.column_stack([np.ones(len(rows))] + [[r["features"][f] for r in rows] for f in FEATURES])
    yv = lambda rows: np.array([r["y_fail"] for r in rows], float)
    theta = fit_logistic(X(cal), yv(cal))
    p = _sigmoid(X(est) @ theta)
    q = [r["question_id"] for r in est]
    out = {**dict(zip(("theta0", "theta1_s", "theta2_n", "theta3_a"), map(float, theta))),
           "calibration_questions": len({r["question_id"] for r in cal}), "calibration_traces": len(cal),
           "estimation_questions": len(set(q)), "estimation_traces": len(est)}
    out.update(heldout_metrics(p, yv(est), q))
    out.update(cluster_bootstrap_metrics(p, yv(est), q, B=B))
    return out


# ---------------------------------------------------------------- consistency of reported metrics

def max_auroc_for_brier(brier: float, prevalence: float) -> float:
    """Diagnostic for reported (Brier, AUROC) pairs under a binormal, perfectly calibrated model:
    the AUROC that a calibrated score with this Brier score would have at this prevalence.
    A reported AUROC far below it means the Brier score is better than the reported
    discrimination allows (or the prevalence/weighting is not what is assumed)."""
    from statistics import NormalDist
    nd = NormalDist()

    def calibrated_brier(dprime):
        xs = np.linspace(-8, 8, 4001)
        f1 = np.exp(-0.5 * (xs - dprime) ** 2) / math.sqrt(2 * math.pi)
        f0 = np.exp(-0.5 * xs ** 2) / math.sqrt(2 * math.pi)
        post = prevalence * f1 / (prevalence * f1 + (1 - prevalence) * f0)
        dens = prevalence * f1 + (1 - prevalence) * f0
        return float(np.trapezoid(post * (1 - post) * dens, xs))

    lo, hi = 0.0, 10.0
    if calibrated_brier(lo) <= brier:
        return 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        if calibrated_brier(mid) > brier:
            lo = mid
        else:
            hi = mid
    return nd.cdf(hi / math.sqrt(2))


def implied_prevalence_range(brier: float, auc: float) -> tuple[float, float]:
    """Prevalences at which a calibrated binormal score with the reported AUROC has a Brier
    score no greater than the reported one (i.e. where the pair is attainable)."""
    grid = np.linspace(0.001, 0.5, 500)
    ok = [g for g in grid if max_auroc_for_brier(brier, g) <= auc + 1e-9]
    return (float(min(ok)), float(max(ok))) if ok else (float("nan"), float("nan"))


def sweep(records, decide, grid: dict) -> list[dict]:
    """Robustness sweep: decide(records, **params) -> list of booleans (e.g. promotions).
    Reports counts, absolute change in percentage points and relative change, separately."""
    base_params = {k: v[0] for k, v in grid.items()}
    base = np.asarray(decide(records, **base_params), bool)
    out = []
    for name, values in grid.items():
        for v in values:
            params = dict(base_params, **{name: v})
            d = np.asarray(decide(records, **params), bool)
            out.append({"parameter": name, "value": v, "count": int(d.sum()), "rate": float(d.mean()),
                        "change_pp": 100 * float(d.mean() - base.mean()),
                        "change_relative_pct": 100 * float((d.sum() - base.sum()) / base.sum()) if base.sum() else None,
                        "decisions_flipped": int(np.sum(d != base))})
    return out
