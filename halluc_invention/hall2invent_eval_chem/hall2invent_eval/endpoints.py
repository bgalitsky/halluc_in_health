"""Question-level reproducible endpoints of Section 14.3 (Eqs. 22-27).

Every endpoint is expressed as per-question sufficient statistics (numerator, denominator)
over the full active question list, so that

  * point estimates are ratios of sums,
  * questions outside an endpoint's population carry denominator 0,
  * cluster bootstrap and paired randomization (stats.py) resample whole question blocks,
    and conditional denominators are automatically recomputed in every replicate.

Failure-inclusive rules from the paper are enforced here:
  repair success and HIY: every eligible question counts, failures and no-candidate rows give 0;
  residual errors: assertion-level, so questions without assertions drop out -> the completion
  base is reported alongside;
  unsafe promotion: candidate level (undefined with no promotions) and question level (/|Q|).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .fca import PASS, all_hard_pass
from .records import Study

ENDPOINTS = ("detection_f1", "repair_success", "hiy", "total_error", "reasoning_error",
             "unsafe_candidate", "unsafe_question", "human_minutes", "machine_seconds", "wall_minutes")


def _chars(intervals) -> set:
    s = set()
    for iv in intervals or []:
        a, b = int(iv[0]), int(iv[1])
        if b < a:
            raise ValueError(f"bad span {iv}")
        s.update(range(a, b))
    return s


def detection_counts(row: dict) -> tuple[int, int, int]:
    """Character-level TP, FP, FN for one initial-response stream (half-open spans)."""
    gold = _chars(row.get("gold"))
    pred = _chars(row.get("pred")) if row.get("pred") is not None else set()
    return len(gold & pred), len(pred - gold), len(gold - pred)


def candidate_admissible(c: dict) -> bool:
    """r_qm component: clears the target function AND satisfies every encoded hard constraint."""
    return c.get("target") == PASS and bool(c.get("hard")) and all_hard_pass(c["hard"]) == 1


def sufficient_stats(st: Study) -> tuple[list[str], dict]:
    """Returns (question order, stats[endpoint][method] -> (num array, den array))."""
    qids = st.active
    pos = {q: i for i, q in enumerate(qids)}
    elig = set(st.eligible)
    methods = st.methods
    n = len(qids)
    S = {e: {m: (np.zeros(n), np.zeros(n)) for m in methods} for e in ENDPOINTS}
    reg = {(r["question_id"], r["method"]): r for r in st.register}

    missing = [(q, m) for q in qids for m in methods if (q, m) not in reg]
    if missing:
        raise ValueError(f"{len(missing)} active question-method pairs missing from the execution "
                         f"register, e.g. {missing[:3]}. Failures must be registered, not dropped.")

    cands = st.by("candidates")
    for (q, m), rows in cands.items():
        if q not in pos:
            continue
        i = pos[q]
        if q in elig:
            S["repair_success"][m][0][i] = float(any(candidate_admissible(c) for c in rows))
            S["hiy"][m][0][i] = float(any(c.get("decision") == "promoted" for c in rows))
        prom = [c for c in rows if c.get("decision") == "promoted"]
        if any(c.get("unsafe") is None for c in prom):
            raise ValueError(f"promoted candidate without unsafety adjudication for {q}/{m}")
        S["unsafe_candidate"][m][0][i] = sum(bool(c["unsafe"]) for c in prom)
        S["unsafe_candidate"][m][1][i] = len(prom)
        S["unsafe_question"][m][0][i] = float(any(c["unsafe"] for c in prom))
    for m in methods:
        for q in elig:
            if q in pos:
                S["repair_success"][m][1][pos[q]] = 1.0
                S["hiy"][m][1][pos[q]] = 1.0
        S["unsafe_question"][m][1][:] = 1.0                  # denominator |Q|

    for r in st.spans:
        if r["question_id"] not in pos or not r.get("has_response", True):
            continue                                          # no stream -> reported separately
        tp, fp, fn = detection_counts(r)
        i, m = pos[r["question_id"]], r["method"]
        S["detection_f1"][m][0][i] += 2 * tp
        S["detection_f1"][m][1][i] += 2 * tp + fp + fn

    for a in st.assertions:
        if a["question_id"] not in pos:
            continue
        i, m = pos[a["question_id"]], a["method"]
        S["total_error"][m][0][i] += bool(a["erroneous"])
        S["total_error"][m][1][i] += 1
        S["reasoning_error"][m][0][i] += bool(a["erroneous"]) and a.get("error_type") == "reasoning"
        S["reasoning_error"][m][1][i] += 1

    for (q, m), r in reg.items():
        if q not in pos:
            continue
        i = pos[q]
        for e in ("human_minutes", "machine_seconds", "wall_minutes"):
            v = r.get(e)
            if v is not None:                                 # missing cost -> coverage < 1, reported
                S[e][m][0][i] = float(v)
                S[e][m][1][i] = 1.0
    return qids, S


def ratio(num, den):
    d = float(np.sum(den))
    return None if d == 0 else float(np.sum(num)) / d


def point_estimates(st: Study) -> list[dict]:
    qids, S = sufficient_stats(st)
    reg = st.by("register")
    has_cand = {(c["question_id"], c["method"]) for c in st.candidates}
    out = []
    for m in st.methods:
        rec = {"method": m}
        for e in ENDPOINTS:
            rec[e] = ratio(*S[e][m])
        # denominators and non-response bases (the paper requires them next to each fraction)
        rec["n_active"] = len(qids)
        rec["n_eligible"] = int(np.sum(S["repair_success"][m][1]))
        rec["n_promoted_candidates"] = int(np.sum(S["unsafe_candidate"][m][1]))
        rec["n_assertions"] = int(np.sum(S["total_error"][m][1]))
        rec["questions_with_assertions"] = int(np.sum(S["total_error"][m][1] > 0))
        rec["streams_scored"] = sum(1 for r in st.spans if r["method"] == m and r.get("has_response", True))
        rec["streams_no_response"] = sum(1 for r in st.spans if r["method"] == m and not r.get("has_response", True))
        rec["effort_coverage"] = float(np.mean(S["human_minutes"][m][1])) if qids else None
        rec["operational_failures"] = sum(1 for q in qids if reg[(q, m)][0]["status"] != "ok")
        rec["eligible_no_candidate"] = sum(1 for q in st.eligible if (q, m) not in has_cand)
        out.append(rec)
    return out


def detection_precision_recall(st: Study) -> list[dict]:
    tot = defaultdict(lambda: [0, 0, 0])
    for r in st.spans:
        if r.get("has_response", True):
            tp, fp, fn = detection_counts(r)
            t = tot[r["method"]]
            t[0] += tp; t[1] += fp; t[2] += fn
    rows = []
    for m, (tp, fp, fn) in sorted(tot.items()):
        P = tp / (tp + fp) if tp + fp else None
        R = tp / (tp + fn) if tp + fn else None
        rows.append({"method": m, "TP_chars": tp, "FP_chars": fp, "FN_chars": fn, "precision": P,
                     "recall": R, "F1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None})
    return rows
