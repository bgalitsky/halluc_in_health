"""Exact reproduction of the Section 10.1 reactor-retrofit example (Tables 2 and 3)."""
from __future__ import annotations

from fractions import Fraction as F

from .fca import (FAIL, PASS, FormalContext, Implication, classify, implication_deviation,
                  novelty_fca, residual_search, select_anchor)

# Table 2 (attributes a-f, unit weights)
TABLE2 = {
    "K1": set("abcd"),   # cooled reaction and heat recovery
    "K2": set("abce"),   # cooled and monitored reaction
    "K3": set("abef"),   # monitored reaction with isolation
    "K4": set("acef"),   # cooled reaction without recovery stage
}
RULES = [Implication(frozenset("f"), frozenset("e")), Implication(frozenset("e"), frozenset("a"))]


def brief(B):          # O(B) = 1[{a,b,c,f} ⊆ B]
    return PASS if set("abcf") <= B else FAIL


def rule(X, Y):
    return lambda B: PASS if (not set(X) <= B) or set(Y) <= B else FAIL


def run() -> dict:
    ctx = FormalContext(TABLE2, attributes=frozenset("abcdef"))
    B0 = frozenset("abcdf")
    a = select_anchor(ctx, B0)
    out = {
        "core_weights": [a.cores[k] for k in sorted(TABLE2)],
        "jaccard": [a.similarities[k] for k in sorted(TABLE2)],
        "anchor": a.anchor_id, "core": "".join(sorted(a.core)), "c_star": a.c_star,
        "class": classify(a.c_star, 3),
        "residual0": "".join(sorted(B0 - a.core)),
        "U_sigma_B0": implication_deviation(B0, RULES)[0],
        "N_FCA_B0": novelty_fca(ctx, B0),
    }
    search = residual_search(core=a.core, residual0=B0 - a.core, allowed="abcdef",
                             target=brief, hard={"f=>e": rule("f", "e"), "e=>a": rule("e", "a")})
    out["table3"] = [("{" + ",".join(sorted(r.residual)) + "}" if r.residual else "∅", r.target,
                      r.constraints["f=>e"], r.edit_cost, "yes" if r.eligible else "no")
                     for r in sorted(search["rows"], key=lambda r: (len(r.residual), sorted(r.residual)))]
    B1 = a.core | search["optimal"][0].residual
    out["repair"] = "".join(sorted(B1))
    out["repair_status"] = search["status"]
    out["jaccard_B1"] = [ctx.jaccard(B1, TABLE2[k]) for k in sorted(TABLE2)]
    out["N_FCA_B1"] = novelty_fca(ctx, B1)
    out["novelty_increase"] = out["N_FCA_B1"] - out["N_FCA_B0"]
    out["bottom_concept_novelty_B1"] = 1 - ctx.jaccard(B1, ctx.attributes)   # the paper's "misleading zero"
    return out


EXPECTED = {
    "core_weights": [4, 3, 3, 3],
    "jaccard": [F(4, 5), F(1, 2), F(1, 2), F(1, 2)],
    "anchor": "K1", "core": "abcd", "class": "incremental", "residual0": "f",
    "N_FCA_B0": F(1, 5), "repair": "abcdef", "jaccard_B1": [F(2, 3)] * 4,
    "N_FCA_B1": F(1, 3), "novelty_increase": F(2, 15), "bottom_concept_novelty_B1": 0,
    "table3": [("∅", "fail", "pass", 1, "no"), ("{e}", "fail", "pass", 2, "no"),
               ("{f}", "pass", "fail", 0, "no"), ("{e,f}", "pass", "pass", 1, "yes")],
}


def check() -> list[str]:
    got = run()
    return [f"{k}: paper {v!r}, computed {got[k]!r}" for k, v in EXPECTED.items() if got[k] != v]
