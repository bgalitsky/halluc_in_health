#!/usr/bin/env python3
"""Hall2Invent evaluation driver (Sections 10, 13 and 14 of the manuscript).

  python run_evaluation.py dataset   --json halluc2invention_1000_with_answers.json
  python run_evaluation.py worked-example
  python run_evaluation.py check-reported
  python run_evaluation.py synth     --data data/            # synthetic inputs, NOT study results
  python run_evaluation.py all       --data data/ --out results/ [--B 10000 --perm 100000]
  (sections: accounting | endpoints | contrasts | candidates | calibration | factorial | power)

Contrast family (Table 12) is read from --family JSON:
  [{"name": "...", "endpoint": "hiy", "a": "full", "b": "structured_ideation"}, ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from hall2invent_eval import accounting, candidate_metrics, calibration, consistency, endpoints, factorial
from hall2invent_eval import stats, worked_example
from hall2invent_eval.records import Study, read_jsonl

DEFAULT_FAMILY = [
    {"name": "HIY: full vs structured ideation", "endpoint": "hiy", "a": "full", "b": "structured_ideation"},
    {"name": "Repair: full vs constraint checking", "endpoint": "repair_success", "a": "full", "b": "constraint_checking"},
    {"name": "HIY: full vs ALP w/o counter-abduction", "endpoint": "hiy", "a": "full", "b": "alp_no_counter_abduction"},
    {"name": "Unsafe (question level): full vs structured ideation", "endpoint": "unsafe_question", "a": "full", "b": "structured_ideation"},
    {"name": "Human minutes/question: full vs structured ideation", "endpoint": "human_minutes", "a": "full", "b": "structured_ideation"},
]


class Report:
    def __init__(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.parts = []

    def table(self, key, title, rows, cols=None, note=""):
        if not rows:
            return
        cols = cols or list(dict.fromkeys(k for r in rows for k in r))
        with open(self.out / f"{key}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in rows:
            lines.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
        self.parts.append("\n".join(lines) + ("\n\n" + note if note else "") + "\n")

    def save(self):
        p = self.out / "report.md"
        p.write_text("# Hall2Invent evaluation report\n\n" + "\n".join(self.parts))
        return p


def _fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.2e}" if v != 0 and abs(v) < 1e-3 else f"{v:.3f}"
    if isinstance(v, tuple):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


# ---------------------------------------------------------------- sections

def sec_accounting(st, rep):
    rep.table("flow", "Population and candidate accounting (observed vs reported)", accounting.check_flow(st),
              note="On the study's linked records every row should match; a mismatch means the reported count "
                   "cannot be reproduced from them. Synthetic data match only the population sizes.")
    g = accounting.check_gates(st)
    rep.table("gate_violations", "Promotions that violate a mandatory gate (Section 14.10)",
              g or [{"candidate_id": "none", "method": "-", "violations": "no violations"}])


def sec_endpoints(st, rep, B, sector=None, tag=""):
    sub = st.subset(sector)
    qids, S = endpoints.sufficient_stats(sub)
    pe = {r["method"]: r for r in endpoints.point_estimates(sub)}
    rows = []
    for m in sub.methods:
        rec = {"method": m}
        for e in ("detection_f1", "repair_success", "hiy", "total_error", "reasoning_error",
                  "unsafe_candidate", "unsafe_question", "human_minutes", "machine_seconds", "wall_minutes"):
            num, den = S[e][m]
            if np.sum(den) == 0:
                rec[e] = None
                continue
            b = stats.bootstrap_ratio(num, den, B=B)
            rec[e] = f"{b['estimate']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}]"
        rows.append(rec)
    label = f" — {sector} questions" if sector else ""
    rep.table(f"endpoints{tag}", f"Question-level endpoints with question-cluster 95% CIs (B={B}){label}", rows,
              note="Repair success and HIY: denominator N_H (failures count 0). Errors: per adjudicated assertion. "
                   "Unsafe: candidate level (/promoted) and question level (/|Q|). Effort components are never summed.")
    rep.table(f"denominators{tag}", f"Denominators and non-response bases{label}",
              [{k: v for k, v in r.items() if not isinstance(v, float) or k == "effort_coverage"} for r in pe.values()])
    rep.table(f"detection_pr{tag}", f"Character-level detection precision/recall{label}",
              endpoints.detection_precision_recall(sub))


def sec_contrasts(st, rep, B, P, family):
    qids, S = endpoints.sufficient_stats(st)
    rows, raw = [], {}
    for f in family:
        nA, dA = S[f["endpoint"]][f["a"]]
        nB, dB = S[f["endpoint"]][f["b"]]
        bt = stats.bootstrap_paired_diff(nA, dA, nB, dB, B=B)
        rt = stats.randomization_test(nA, dA, nB, dB, B=P)
        raw[f["name"]] = rt["p"]
        rows.append({"contrast": f["name"], "diff": bt["diff"], "ci_low": bt["ci_low"], "ci_high": bt["ci_high"],
                     "p_unadjusted": rt["p"], "extreme_count": rt["extreme_count"], "permutations": rt["B"]})
    adj = stats.holm(raw)
    for r in rows:
        r["p_holm"] = adj[r["contrast"]]
    rep.table("contrasts", "Full-minus-comparator contrasts (Table 12 analogue)", rows,
              note=f"Percentile CI from {B} paired question-cluster bootstrap resamples (seed {stats.BOOT_SEED}); "
                   f"p from {P} Monte Carlo within-question label swaps, (b+1)/(B+1), two-sided; "
                   f"Holm over the {len(family)} contrasts listed (the declared family).")
    # reasoning-error share of initial errors, question-block bootstrap (Section 14.2)
    seen, num, den = set(), [], []
    for r in st.spans:
        if r["question_id"] in seen:
            continue
        seen.add(r["question_id"])
        g = r.get("gold") or []
        num.append(sum(1 for x in g if len(x) > 2 and x[2] == "reasoning"))
        den.append(len(g))
    if sum(den):
        b = stats.cluster_share(num, den, B=B)
        rep.table("reasoning_share", "Reasoning-error share of adjudicated initial error spans (Section 14.2)",
                  [{"reasoning_spans": sum(num), "error_spans": sum(den), "share": b["estimate"],
                    "ci_low": b["ci_low"], "ci_high": b["ci_high"], "question_clusters": sum(1 for d in den if d)}])


def sec_candidates(st, rep):
    rows = []
    for m in st.methods:
        c = [x for x in st.candidates if x["method"] == m]
        r = [x for x in st.repairs if x["method"] == m]
        rows.append({"method": m, **candidate_metrics.all_candidate_metrics(c, r)})
    cols = ["method", "CSR", "CSR_n", "CN", "CN_median", "CN_IQR", "CN_coverage", "FNR", "AuditCoverage",
            "CPR", "CPR_n", "RRS", "RRS_n", "ASR", "ASR_n_unknown", "VB_h", "VB_s", "VB_c", "VB_v", "VB_u",
            "Brier", "ECE", "U", "U_rating_coverage"]
    rep.table("candidate_metrics", "Candidate- and repair-level metrics (Section 13.3)", rows, cols,
              note="Unknown outcomes are not passes; FNR is an audited-subset estimate when AuditCoverage < 1.")


def sec_calibration(st, rep, B):
    traces = [c for c in st.candidates if c.get("features") and c.get("y_fail") is not None]
    if not traces:
        return
    split = {q["question_id"]: q["split"] for q in st.questions if q["active"] and q.get("split")}
    if not split:
        split = calibration.split_questions([t["question_id"] for t in traces])
    r = calibration.run(traces, split, B=min(B, 2000))
    rep.table("calibration", "Risk calibration on held-out questions (Section 14.9)", [r],
              note="Brier is shown trace-weighted and question-weighted; compare with the constant-prevalence "
                   "reference. CIs: question-cluster bootstrap.")


def sec_factorial(data, rep, B):
    p = Path(data) / "factorial.jsonl"
    if not p.exists():
        return
    rows = read_jsonl(p)
    by = {}
    for r in rows:
        by.setdefault(r["cell"], {})[r["question_id"]] = r["y"]
    qs = sorted(set.intersection(*(set(v) for v in by.values())))
    Y = {c: [by[c][q] for q in qs] for c in factorial.CELLS}
    res = factorial.bootstrap_contrasts(Y, B=B)
    rep.table("factorial", "2x2 factorial: core preservation x counter-abduction (Section 14.8)",
              [{"contrast": k, **v} for k, v in res.items()],
              note=f"{len(qs)} questions observed in all four cells; local effects do not establish additivity.")


def sec_power(rep):
    rep.table("power", "Questions required for a 0.05 paired difference at alpha 0.01, power 0.80",
              factorial.power_table(),
              note="Depends on the discordance rate psi, which protocol OSF-INV-2026-B does not state.")


def sec_check(rep):
    rows = consistency.run_all()
    rep.table("check_reported", "Consistency audit of values reported in Section 14", rows,
              note="flag = reported values that cannot all hold as stated; see detail.")
    errs = worked_example.check()
    rep.table("worked_example", "Section 10.1 worked example reproduced exactly",
              [{"result": "all quantities match" if not errs else "; ".join(errs)}])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["dataset", "worked-example", "check-reported", "synth", "all", "accounting",
                                        "endpoints", "contrasts", "candidates", "calibration", "factorial", "power"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--json", help="path to halluc2invention_1000_with_answers.json")
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--perm", type=int, default=100_000)
    ap.add_argument("--family", help="JSON file declaring the contrast family")
    ap.add_argument("--sector", default="chemical", help="sector for the Section 14.5 tables")
    a = ap.parse_args(argv)

    if a.command == "dataset":
        print(json.dumps(accounting.check_dataset(a.json), indent=1))
        return 0
    if a.command == "worked-example":
        r = worked_example.run()
        for k, v in r.items():
            print(f"{k}: {v}")
        print("matches paper:", not worked_example.check())
        return 0
    if a.command == "synth":
        from hall2invent_eval.synth import generate
        generate(a.data)
        print(f"synthetic inputs written to {a.data}/ (NOT study results)")
        return 0

    rep = Report(a.out)
    if a.command == "check-reported":
        sec_check(rep)
        print(rep.save())
        return 0
    st = Study.load(a.data)
    family = json.loads(Path(a.family).read_text()) if a.family else DEFAULT_FAMILY
    c = a.command
    if c in ("all", "accounting"): sec_accounting(st, rep)
    if c in ("all", "endpoints"):
        sec_endpoints(st, rep, a.B)
        sec_endpoints(st, rep, a.B, sector=a.sector, tag=f"_{a.sector}")
    if c in ("all", "contrasts"): sec_contrasts(st, rep, a.B, a.perm, family)
    if c in ("all", "candidates"): sec_candidates(st, rep)
    if c in ("all", "calibration"): sec_calibration(st, rep, a.B)
    if c in ("all", "factorial"): sec_factorial(a.data, rep, a.B)
    if c in ("all", "power"): sec_power(rep)
    if c == "all": sec_check(rep)
    print(rep.save())
    return 0


if __name__ == "__main__":
    sys.exit(main())
