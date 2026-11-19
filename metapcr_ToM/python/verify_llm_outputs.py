"""Verify claims extracted from LLM answers against case records.

This is the hook for reproducing the paper's LLM experiments: an LLM (or an
extraction step applied to its free-text answer) emits typed claims; MetaPCR
checks each claim against the grounded case record.

Usage
    python3 python/verify_llm_outputs.py --facts cases.pl --claims claims.jsonl \
        --out verified.jsonl [--modes full,no_ca,no_bridge,native]

claims.jsonl, one object per line:
    {"id": "q17", "case": "jar", "claim": "belief(karen,jar,3,tea,lookback(e1))"}

Claim forms (see prolog/verifier.pl):
    world(Obj,T,Val)
    belief(Agent,Obj,T,Val,Route)        Route: lookback(E) | prior | world | no_evidence | any
    knows(Agent,Obj,T,Val,Route)         Route: belief_and_world | belief | world
    revised(Agent,Obj,T0,T1,Outcome,Route)
                                         Outcome: replace(V) | retain(V) | suspend
                                         Route: transition | abduce(V) | inertia | testimony(Speaker)
    motive(Action,Hypothesis,categorical|possible,AdoptedAssumptions)
    predict(Agent,T,Obj,Action,belief|world)
    nested(Outer,Inner,Obj,T,Val)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from prolog import run_queries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts", nargs="+", required=True)
    ap.add_argument("--claims", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="full")
    a = ap.parse_args()
    modes = a.modes.split(",")
    facts = []
    for f in a.facts:
        facts += [ln for ln in Path(f).read_text().splitlines() if ln.strip()]
    claims = [json.loads(ln) for ln in Path(a.claims).read_text().splitlines() if ln.strip()]
    qs = [(f"{c['id']}|{m}", f"verify({m},{c['case']},{c['claim']})") for c in claims for m in modes]
    out = run_queries(facts, qs)
    with open(a.out, "w") as fh:
        for c in claims:
            c = dict(c)
            c["status"] = {m: out[f"{c['id']}|{m}"] for m in modes}
            fh.write(json.dumps(c) + "\n")
    acc = {m: sum(out[f"{c['id']}|{m}"] == "accepted" for c in claims) for m in modes}
    print(json.dumps({"n_claims": len(claims), "accepted": acc}))


if __name__ == "__main__":
    main()
