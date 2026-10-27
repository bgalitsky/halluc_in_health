"""Data accounting and gate consistency (Sections 14.1-14.2, 14.10; Tables 4-6).

check_dataset()    verifies the public Hall2Invent JSON against the documented release
check_flow()       verifies that observed records reproduce the reported population counts
check_gates()      verifies every candidate's terminal decision against its gate outcomes
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

from .fca import PASS
from .records import Study

DOCUMENTED_SHA256 = "597bf6c7a92effd77b4f6ee968123dcc6121254b85e4e47955d3b4a9cf67eaee"
RECORD_FIELDS = {"id", "domain", "trigger_type", "research_question", "intent",
                 "hallucinated_answer", "invention_description", "acceptability"}

REPORTED = {   # Sections 14.1-14.2, 14.9 and Tables 4-6
    "source_records": 1000, "domains": 25, "per_domain": 40,
    "excluded_syntax": 82, "excluded_out_of_scope": 68, "active": 850,
    "eligible": 642, "error_free": 208,
    "eligible_by_sector": {"chemical": 295, "systems": 188, "mechanical": 159},
    "error_free_by_sector": {"chemical": 94, "systems": 62, "mechanical": 52},
    "error_spans": 842, "reasoning_error_spans": 556,
    "candidates": 1845, "screens": 912, "promotions": 514, "collisions": 398,
    "constraint_violation_timeout": 378, "invariant_drift": 295, "parsing_failure": 260,
    "eligible_no_candidate": 18, "calibration_questions": 170, "estimation_questions": 680,
    "calibration_traces": 369, "estimation_traces": 1476,
}


def check_dataset(path) -> dict:
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    d = json.loads(raw)
    cases = d["cases"] if isinstance(d, dict) else d
    dom = Counter(c["domain"] for c in cases)
    fields = Counter(k for c in cases for k in c)
    ids = [c["id"] for c in cases]
    return {"sha256": sha, "sha256_matches_documented": sha == DOCUMENTED_SHA256,
            "version": d.get("version") if isinstance(d, dict) else None,
            "records": len(cases), "unique_ids": len(set(ids)), "domains": len(dom),
            "records_per_domain": sorted(set(dom.values())),
            "fields_complete": all(fields[f] == len(cases) for f in RECORD_FIELDS),
            "acceptability": dict(Counter(c["acceptability"] for c in cases)),
            "matches_reported_structure": len(cases) == 1000 and len(dom) == 25 and set(dom.values()) == {40}}


def check_flow(st: Study) -> list[dict]:
    """Observed counts from linked records next to the reported counts."""
    q = st.questions
    act = [x for x in q if x["active"]]
    el = [x for x in act if x["eligible"]]
    obs = {
        "source_records": len(q),
        "excluded_syntax": sum(x.get("exclusion") == "syntax" for x in q),
        "excluded_out_of_scope": sum(x.get("exclusion") == "out_of_scope" for x in q),
        "active": len(act), "eligible": len(el), "error_free": len(act) - len(el),
        "candidates": len(st.candidates),
        "screens": sum(c.get("prior_art") in ("clear", "collision") for c in st.candidates),
        "promotions": sum(c.get("decision") == "promoted" for c in st.candidates),
        "collisions": sum(c.get("reject_label") == "collision" for c in st.candidates),
        "constraint_violation_timeout": sum(c.get("reject_label") == "constraint_violation_timeout" for c in st.candidates),
        "invariant_drift": sum(c.get("reject_label") == "invariant_drift" for c in st.candidates),
        "parsing_failure": sum(c.get("reject_label") == "parsing_failure" for c in st.candidates),
        "calibration_questions": sum(x.get("split") == "calibration" for x in act),
        "estimation_questions": sum(x.get("split") == "estimation" for x in act),
    }
    for s in ("chemical", "systems", "mechanical"):
        obs.setdefault("eligible_by_sector", {})[s] = sum(x.get("sector") == s for x in el)
        obs.setdefault("error_free_by_sector", {})[s] = sum(x.get("sector") == s and not x["eligible"] for x in act)
    spans = [g for r in st.spans for g in (r.get("gold") or [])]
    if spans:
        # gold spans are stored once per stream; count each question's initial-response spans once
        seen, n_err, n_reason = set(), 0, 0
        for r in st.spans:
            if r["question_id"] in seen:
                continue
            seen.add(r["question_id"])
            n_err += len(r.get("gold") or [])
            n_reason += sum(1 for g in r.get("gold") or [] if len(g) > 2 and g[2] == "reasoning")
        obs["error_spans"], obs["reasoning_error_spans"] = n_err, n_reason
    rows = []
    for k, rep in REPORTED.items():
        if k in obs:
            rows.append({"quantity": k, "reported": rep, "observed": obs[k], "match": obs[k] == rep})
    return rows


def check_gates(st: Study) -> list[dict]:
    """Section 14.10: promotion requires every mandatory gate to pass; unknown never promotes;
    HIY questions must be a subset of repair-success questions."""
    problems = []
    for c in st.candidates:
        if c.get("decision") != "promoted":
            continue
        why = []
        if c.get("target") != PASS:
            why.append(f"target={c.get('target')}")
        if not c.get("hard") or any(v != PASS for v in c["hard"].values()):
            why.append("hard constraint not all pass")
        if c.get("cls") == "incremental" and c.get("core_preserved") is not True:
            why.append("core not preserved")
        if c.get("prior_art") != "clear":
            why.append(f"prior_art={c.get('prior_art')}")
        if c.get("cls") == "novel" and c.get("evidence") != PASS:
            why.append(f"evidence={c.get('evidence')}")
        if why:
            problems.append({"candidate_id": c["candidate_id"], "method": c["method"], "violations": "; ".join(why)})
    from .endpoints import candidate_admissible
    rep, hiy = set(), set()
    for c in st.candidates:
        if candidate_admissible(c):
            rep.add((c["question_id"], c["method"]))
        if c.get("decision") == "promoted":
            hiy.add((c["question_id"], c["method"]))
    for q, m in sorted(hiy - rep):
        problems.append({"candidate_id": "-", "method": m, "violations": f"{q}: promoted but no admissible candidate"})
    return problems
