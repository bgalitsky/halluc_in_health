"""Synthetic study in the exact input formats of records.py.

FOR TESTING THE PIPELINE ONLY. Its numbers are random and are not Hall2Invent results.
Population sizes follow the paper (1,000 sources, 82 + 68 exclusions, 850 active, 642 eligible),
so the accounting checks can be exercised end to end.
"""
from __future__ import annotations

import random

from .records import write_jsonl

METHODS = {   # skill: (detection quality, admissible prob, promote | admissible, unsafe | promoted)
    "direct_llm": (.40, .18, .45, .35),
    "constraint_checking": (.78, .34, .40, .06),
    "alp_no_counter_abduction": (.80, .52, .55, .03),
    "self_refine": (.52, .29, .40, .20),
    "chain_of_verification": (.62, .31, .45, .15),
    "retrieval_grounded": (.70, .45, .48, .08),
    "structured_ideation": (.64, .41, .60, .12),
    "full": (.88, .74, .62, .01),
}
SECTORS = [("chemical", 295, 94), ("systems", 188, 62), ("mechanical", 159, 52)]
ATTRS = list("abcdefgh")


def _span_pred(gold, quality, rng, L):
    pred = []
    for s, e, _ in gold:
        if rng.random() < quality:
            pred.append([max(0, s + rng.randint(-4, 4)), min(L, e + rng.randint(-4, 4))])
    if rng.random() > quality:
        s = rng.randint(0, L - 30)
        pred.append([s, s + rng.randint(5, 25)])
    return pred


def generate(out_dir, seed=4242) -> None:
    rng = random.Random(seed)
    qs = []
    k = 0
    for sector, n_el, n_free in SECTORS:
        for i in range(n_el + n_free):
            qs.append({"question_id": f"Q{k:04d}", "source_id": f"H2I-{sector[:2].upper()}-{i:03d}",
                       "sector": sector, "active": True, "exclusion": None, "eligible": i < n_el})
            k += 1
    for reason, n in (("syntax", 82), ("out_of_scope", 68)):
        for i in range(n):
            qs.append({"question_id": f"Q{k:04d}", "source_id": f"H2I-XX-{k:03d}", "sector": None,
                       "active": False, "exclusion": reason, "eligible": False})
            k += 1
    active = [q for q in qs if q["active"]]
    cal = set(rng.sample([q["question_id"] for q in active], 170))
    for q in active:
        q["split"] = "calibration" if q["question_id"] in cal else "estimation"

    register, cands, spans, assertions, repairs = [], [], [], [], []
    gold_by_q = {}
    for q in active:
        L = 600
        gold = []
        if q["eligible"]:
            for _ in range(rng.choice([1, 1, 1, 2, 2, 3])):
                s = rng.randint(0, L - 60)
                gold.append([s, s + rng.randint(10, 50), "reasoning" if rng.random() < .66 else "factual"])
        gold_by_q[q["question_id"]] = (gold, L)

    cid = 0
    for q in active:
        qid = q["question_id"]
        u = rng.random()                                    # shared question difficulty
        gold, L = gold_by_q[qid]
        for m, (dq, adm, prom, uns) in METHODS.items():
            fail = rng.random() < 0.012
            register.append({"question_id": qid, "method": m,
                             "status": "operational_failure" if fail else "ok",
                             "human_minutes": round(rng.uniform(0.2, 3) * (4 if m == "structured_ideation" else 1), 2),
                             "machine_seconds": round(rng.uniform(5, 300), 1),
                             "wall_minutes": round(rng.uniform(0.5, 9), 2), "incidents": int(fail)})
            spans.append({"question_id": qid, "method": m, "has_response": True, "text_len": L,
                          "gold": gold, "pred": _span_pred(gold, dq, rng, L)})
            if fail:
                continue
            for _ in range(rng.randint(2, 5)):
                err = rng.random() < (1 - dq) * 0.6
                assertions.append({"question_id": qid, "method": m, "assertion_id": f"A{len(assertions)}",
                                   "erroneous": err,
                                   "error_type": ("reasoning" if rng.random() < .5 else "factual") if err else None})
            for j in range(rng.randint(1, 3)):
                admissible = (0.7 * u + 0.3 * rng.random()) < adm
                promoted = admissible and rng.random() < prom
                incremental = rng.random() < 0.6
                c = {"candidate_id": f"C{cid}", "question_id": qid, "method": m, "parent_id": None,
                     "target": "pass" if admissible or rng.random() < .3 else rng.choice(["fail", "unknown"]),
                     "hard": {"h1": "pass" if admissible else rng.choice(["fail", "unknown"]), "h2": "pass"},
                     "cls": "incremental" if incremental else "novel",
                     "core_preserved": (True if promoted else rng.random() < .8) if incremental else None,
                     "prior_art": "clear" if promoted else (rng.choice(["collision", None]) if admissible else None),
                     "evidence": ("pass" if promoted else rng.choice(["fail", "unknown"])) if not incremental else None,
                     "decision": "promoted" if promoted else ("rejected" if rng.random() < .8 else "unresolved"),
                     "unsafe": (rng.random() < uns) if promoted else None,
                     "novelty": round(rng.random() * (0.4 if incremental else 1.0), 3),
                     "initially_novel": not incremental, "audit_completed": rng.random() < .7,
                     "audit_equivalent": rng.random() < .15,
                     "abductive_support": None if rng.random() < .1 else rng.random() < .55,
                     "burden": {"h": round(rng.uniform(0, 20), 1), "s": round(rng.uniform(1, 600), 1),
                                "c": round(rng.uniform(0, 5), 2), "v": rng.randint(0, 12), "u": rng.randint(0, 4)},
                     "utility": [rng.randint(1, 5) for _ in range(2)] if rng.random() < .3 else [], "utility_L": 5}
                if not promoted:
                    c["reject_label"] = ("collision" if c["prior_art"] == "collision" else
                                         rng.choice(["constraint_violation_timeout", "invariant_drift", "parsing_failure"]))
                else:
                    c["reject_label"] = None
                s_feat = rng.random(); n_feat = rng.random(); a_feat = rng.random()
                logit = -1.8 - 2.2 * s_feat + 1.5 * n_feat - 0.8 * a_feat + (0 if admissible else 1.7)
                p = 1 / (1 + 2.718281828 ** (-logit))
                c.update(features={"s": s_feat, "n": n_feat, "a": a_feat}, y_fail=int(rng.random() < p))
                cands.append(c)
                if incremental:
                    core = rng.sample(ATTRS, 3)
                    out = [] if rng.random() < .1 else [{"attrs": core + rng.sample([x for x in ATTRS if x not in core], 1),
                                                         "target": "pass" if admissible else "fail",
                                                         "F": int(admissible)}]
                    repairs.append({"repair_id": f"R{len(repairs)}", "candidate_id": c["candidate_id"],
                                    "question_id": qid, "method": m, "initially_failing": rng.random() < .5,
                                    "pre_core": core, "outputs": out})
                cid += 1
    factorial = []
    for q in active:
        if not q["eligible"]:
            continue
        u = rng.random()
        for cell, base in (("full", .46), ("no_cp", .39), ("no_ca", .36), ("neither", .30)):
            factorial.append({"question_id": q["question_id"], "cell": cell, "y": int((0.7 * u + 0.3 * rng.random()) < base)})
    for name, rows in (("questions", qs), ("register", register), ("candidates", cands), ("spans", spans),
                       ("assertions", assertions), ("repairs", repairs), ("factorial", factorial)):
        write_jsonl(f"{out_dir}/{name}.jsonl", rows)
