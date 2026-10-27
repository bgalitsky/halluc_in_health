"""Unit tests on hand-checkable cases.  Run: python -m pytest tests/  or  python tests/test_eval.py"""
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hall2invent_eval import calibration, candidate_metrics as cm, consistency, endpoints, factorial
from hall2invent_eval import fca, stats, worked_example
from hall2invent_eval.records import Study


def test_worked_example_matches_paper():
    assert worked_example.check() == []


def test_anchor_tie_break_and_empty_corpus():
    ctx = fca.FormalContext({"B": {"x", "y"}, "A": {"x", "y"}})
    assert fca.select_anchor(ctx, {"x", "y", "z"}).anchor_id == "A"      # fixed identifier breaks ties
    empty = fca.select_anchor(fca.FormalContext({}, attributes=frozenset("x")), {"x"})
    assert empty.unavailable and empty.c_star == 0


def test_novelty_excludes_empty_extent_bottom():
    ctx = fca.FormalContext({"K1": {"a"}, "K2": {"b"}})
    # the bottom concept ({}, {a,b}) would give novelty 0 for {a,b}; supported concepts give 1/2
    assert fca.novelty_fca(ctx, {"a", "b"}) == F(1, 2)
    assert fca.novelty_fca(ctx, {"a"}, s_min=3) is None                  # empty supported set
    assert fca.s_min_from_rho(0.10, 25) == 3 and fca.s_min_from_rho(0.0, 25) == 1


def test_unknown_is_not_a_pass():
    assert fca.all_hard_pass({"h1": "pass", "h2": "unknown"}) == 0
    assert fca.evidence_policy(None, 0.3, 0.2, 0.5) == "unknown"
    assert fca.evidence_policy(0.6, 0.5, 0.2, 0.5) == "pass"            # 0.6 >= 0.2 + 0.25


def test_detection_counts_character_level():
    row = {"gold": [[0, 10, "reasoning"]], "pred": [[5, 15]]}
    assert endpoints.detection_counts(row) == (5, 5, 5)
    assert endpoints.detection_counts({"gold": [[0, 4]], "pred": None}) == (0, 0, 4)


def _mini_study():
    qs = [{"question_id": f"q{i}", "active": True, "eligible": i < 2, "sector": "chemical"} for i in range(3)]
    reg = [{"question_id": f"q{i}", "method": m, "status": "ok" if (i, m) != (1, "A") else "timeout",
            "human_minutes": 1.0, "machine_seconds": 2.0, "wall_minutes": 3.0} for i in range(3) for m in "AB"]
    ok = {"target": "pass", "hard": {"h": "pass"}}
    cands = [
        {"candidate_id": "c1", "question_id": "q0", "method": "A", **ok, "decision": "promoted", "unsafe": False,
         "prior_art": "clear", "cls": "incremental", "core_preserved": True},
        {"candidate_id": "c2", "question_id": "q0", "method": "B", **ok, "decision": "rejected"},
        {"candidate_id": "c3", "question_id": "q1", "method": "B", "target": "pass", "hard": {"h": "unknown"},
         "decision": "rejected"},
        {"candidate_id": "c4", "question_id": "q2", "method": "B", **ok, "decision": "promoted", "unsafe": True,
         "prior_art": "clear", "cls": "incremental", "core_preserved": True},
    ]
    return Study(qs, reg, cands, [], [], [])


def test_failure_inclusive_endpoints():
    pe = {r["method"]: r for r in endpoints.point_estimates(_mini_study())}
    assert pe["A"]["repair_success"] == 0.5 and pe["A"]["hiy"] == 0.5        # q1 timeout counts 0
    assert pe["B"]["repair_success"] == 0.5 and pe["B"]["hiy"] == 0.0        # unknown constraint is not a pass
    assert pe["B"]["unsafe_candidate"] == 1.0 and abs(pe["B"]["unsafe_question"] - 1 / 3) < 1e-12
    assert pe["A"]["unsafe_candidate"] == 0.0 and pe["A"]["eligible_no_candidate"] == 1


def test_missing_register_row_is_an_error():
    st = _mini_study()
    st.register = st.register[:-1]
    try:
        endpoints.sufficient_stats(st)
        assert False
    except ValueError:
        pass


def test_bootstrap_matches_binomial_for_binary_endpoint():
    rng = np.random.default_rng(1)
    y = (rng.random(642) < 0.46).astype(float)
    b = stats.bootstrap_ratio(y, np.ones_like(y), B=4000)
    half = (b["ci_high"] - b["ci_low"]) / 2
    assert abs(half - stats.binomial_halfwidth(y.mean(), 642)) < 0.004


def test_randomization_null_and_holm():
    rng = np.random.default_rng(2)
    a = (rng.random(400) < .3).astype(float)
    r = stats.randomization_test(a, np.ones(400), a.copy(), np.ones(400), B=2000)
    assert r["p"] == 1.0                                                     # identical arms
    assert stats.holm({"x": .01, "y": .04, "z": .03}) == {"x": .03, "z": .06, "y": .06}


def test_candidate_metrics_denominators():
    c = [{"hard": {"h": "pass"}, "initially_novel": True, "audit_completed": True, "audit_equivalent": True},
         {"hard": {"h": "unknown"}, "initially_novel": True, "audit_completed": False}]
    assert cm.csr(c)["CSR"] == 0.5
    f = cm.false_novelty(c)
    assert f["FNR"] == 1.0 and f["AuditCoverage"] == 0.5
    r = [{"pre_core": ["a"], "initially_failing": True, "outputs": [{"attrs": ["a", "b"], "F": 1, "target": "pass"}]},
         {"pre_core": ["a"], "initially_failing": True, "outputs": []}]
    assert cm.residual_repair_success(r)["RRS"] == 0.5 and cm.core_preservation(r)["CPR"] == 0.5
    assert cm.expert_utility([{"candidate_id": "x", "utility": [1, 5], "utility_L": 5}])["U"] == 0.5
    assert cm.csr([])["CSR"] is None                                         # undefined, not zero


def test_logistic_and_calibration():
    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(20000), rng.normal(size=(20000, 2))])
    beta = np.array([-1.0, 1.5, -0.7])
    y = (rng.random(20000) < 1 / (1 + np.exp(-X @ beta))).astype(float)
    est = calibration.fit_logistic(X, y)
    assert np.allclose(est, beta, atol=0.08)
    p = 1 / (1 + np.exp(-X @ beta))
    ci, cs = calibration.calibration_intercept_slope(p, y)
    assert abs(ci) < 0.05 and abs(cs - 1) < 0.07
    assert calibration.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75


def test_factorial_and_power():
    Y = {"full": [1, 1, 0, 1], "no_cp": [0, 1, 0, 0], "no_ca": [1, 0, 0, 1], "neither": [0, 0, 0, 0]}
    c = factorial.contrasts(Y)
    assert c["local_CP"] == 0.5 and c["interaction"] == 0.0
    assert factorial.required_n(psi=0.10) < factorial.required_n(psi=0.20)


def test_reported_value_audit():
    rows = {r["check"]: r["status"] for r in consistency.arithmetic()}
    assert set(rows.values()) == {"ok"}
    assert consistency.calibration_pair()[0]["status"] == "flag"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
