"""End-to-end evaluation of the MetaPCR mental-state verifier.

    python3 python/run_eval.py [--stories 200] [--belief-cases 400] [--seed 7]

Writes results/metrics.json, results/*.csv and results/REPORT.md.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import re
import time
from pathlib import Path

import numpy as np

import bench
import qq_models
from prolog import ROOT, run_goal, run_queries

RES = ROOT / "results"
REV_MODES = ["full", "no_ca", "omniscient", "monotonic"]
AUDIT_MODES = ["full", "no_ca", "no_bridge", "native"]


def pct(x):
    return round(100.0 * x, 1)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def cluster_bootstrap_diff(groups_a, groups_b, B=10000, seed=0):
    """Paired cluster bootstrap of mean(a) - mean(b); groups_*: dict gid -> list of 0/1."""
    rng = np.random.default_rng(seed)
    gids = sorted(groups_a)
    A = np.array([np.mean(groups_a[g]) for g in gids])
    Bv = np.array([np.mean(groups_b[g]) for g in gids])
    W = np.array([len(groups_a[g]) for g in gids], dtype=float)
    idx = rng.integers(0, len(gids), size=(B, len(gids)))
    diffs = ((A[idx] - Bv[idx]) * W[idx]).sum(1) / W[idx].sum(1)
    point = float(((A - Bv) * W).sum() / W.sum())
    # paired sign-flip randomization test at the group level
    flips = rng.choice([-1, 1], size=(B, len(gids)))
    null = ((A - Bv) * W * flips).sum(1) / W.sum()
    p = float((np.abs(null) >= abs(point) - 1e-12).mean())
    return pct(point), (pct(np.percentile(diffs, 2.5)), pct(np.percentile(diffs, 97.5))), max(p, 1.0 / B)


# ---------------------------------------------------------------------------
def check_supplied_code():
    orig = ROOT / "original"
    r = run_goal([orig / "tom_scenarios.pl"], "catch(run_demo,E,(print_message(error,E)))")
    return dict(stdout=r.stdout.strip().splitlines(), returncode=r.returncode,
                stderr_tail=r.stderr.strip().splitlines()[-3:])


def run_unit_tests():
    r = run_goal([ROOT / "prolog/metapcr.pl", ROOT / "scenarios/paper_cases.pl",
                  ROOT / "tests/test_paper.pl"],
                 "(run_tests -> format('UNIT_OK~n') ; format('UNIT_FAIL~n'))", quiet=False)
    m = re.search(r"All (\d+) tests passed", r.stderr + r.stdout)
    failed = re.findall(r"(\d+) tests? failed", r.stderr + r.stdout)
    return dict(ok="UNIT_OK" in r.stdout, n_passed=int(m.group(1)) if m else None,
                failed=failed)


# ---------------------------------------------------------------------------
def eval_beliefs(items):
    qs = [(q["id"], q["goal"]) for it in items for q in it.queries]
    out = run_queries([f for it in items for f in it.facts], qs)
    rows = []
    for it in items:
        for q in it.queries:
            rows.append(dict(id=q["id"], cat=q["cat"], gold=q["gold"], metapcr=out[q["id"]],
                             **{k: v for k, v in q["baselines"].items()}))
    systems = ["metapcr", "omniscient", "naive_access"]
    by = collections.defaultdict(dict)
    for cat in ["world", "true_belief", "false_belief", "unknown", "unresolved", "ALL_BELIEF"]:
        sel = [r for r in rows if (r["cat"] == cat if cat != "ALL_BELIEF" else r["cat"] != "world")]
        for s in systems:
            vals = [r[s] == r["gold"] for r in sel if s in r]
            if vals:
                by[cat][s] = dict(acc=pct(mean(vals)), n=len(vals))
    prop1 = mean(r["metapcr"] == r["gold"] for r in rows)
    stats = {}
    for base in ("omniscient", "naive_access"):
        ga, gb = collections.defaultdict(list), collections.defaultdict(list)
        for r in rows:
            if r["cat"] == "world":
                continue
            g = r["id"].split("_")[0]
            ga[g].append(int(r["metapcr"] == r["gold"]))
            gb[g].append(int(r[base] == r["gold"]))
        d, ci, p = cluster_bootstrap_diff(ga, gb)
        stats[base] = dict(diff_pp=d, ci95=ci, p=p)
    return dict(by_category=by, proposition1_agreement=pct(prop1), n_queries=len(rows),
                n_cases=len({r["id"].split("_")[0] for r in rows}), metapcr_minus=stats), rows


# ---------------------------------------------------------------------------
def eval_revision(items, tag):
    qs = [(f"{it.cid}|{m}", f"revise({m},{it.queries[0]['goal']})") for it in items for m in REV_MODES]
    out = run_queries([f for it in items for f in it.facts], qs)
    rows = []
    for it in items:
        q = it.queries[0]
        r = dict(cid=it.cid, sid=it.meta["sid"], tmpl=it.meta["tmpl"], cat=it.meta["cat"], gold=q["gold"],
                 salience=bench.salience_baseline(it))
        for m in REV_MODES:
            r[m] = out[f"{it.cid}|{m}"]
        rows.append(r)
    systems = ["salience"] + REV_MODES
    res = {}
    for s in systems:
        pos = [r for r in rows if r["cat"] == "positive"]
        hn = [r for r in rows if r["cat"] == "hard_negative"]
        en = [r for r in rows if r["cat"] == "easy_negative"]
        det = [r[s].startswith("replace") == (r["cat"] == "positive")
               for r in rows if r["cat"] in ("positive", "hard_negative", "easy_negative")]
        by_sid = collections.defaultdict(dict)
        for r in rows:
            by_sid[r["sid"]][r["tmpl"]] = r[s] == r["gold"]
        res[s] = dict(
            accuracy=pct(mean(r[s] == r["gold"] for r in rows)),
            TPR=pct(mean(r[s].startswith("replace") for r in pos)),
            TNR_h=pct(mean(not r[s].startswith("replace") for r in hn)),
            HN_retention=pct(mean(r[s] == r["gold"] for r in hn)),
            TNR_e=pct(mean(not r[s].startswith("replace") for r in en)),
            detection_acc=pct(mean(det)),
            belief_state_acc=pct(mean(r[s] == r["gold"] for r in rows
                                      if r["cat"] in ("positive", "hard_negative", "easy_negative"))),
            pair_pos_hn=pct(mean(d["pos_reading"] and d["hn_effect"] for d in by_sid.values())),
            pair_pos_en=pct(mean(d["pos_reading"] and d["en_irrelevant"] for d in by_sid.values())),
            suspend_acc=pct(mean(r[s] == r["gold"] for r in rows if r["cat"] == "suspend")),
            unresolved_acc=pct(mean(r[s] == r["gold"] for r in rows if r["cat"] == "unresolved")),
        )
    per_tmpl = {}
    for t in bench.REV_TEMPLATES:
        sel = [r for r in rows if r["tmpl"] == t]
        per_tmpl[t] = {s: pct(mean(r[s] == r["gold"] for r in sel)) for s in systems}
    # hard-negative state breakdown (clean setting, Table 9 right block analogue)
    hn = [r for r in rows if r["cat"] == "hard_negative"]
    breakdown = {}
    for s in systems:
        c = collections.Counter("prior" if r[s] == r["gold"] else
                                "replace" if r[s].startswith("replace") else
                                "suspend" if r[s] == "suspend" else "other" for r in hn)
        breakdown[s] = {k: pct(c[k] / len(hn)) for k in ("prior", "replace", "suspend", "other")}
    # Templates are deterministic, so every system scores 0 or 100 on each
    # template; replicating stories adds no sampling variance and no CI is reported.
    deterministic = all(len({r[s] == r["gold"] for r in rows if r["tmpl"] == t}) == 1 for t in per_tmpl for s in systems)
    return dict(setting=tag, n_items=len(rows), n_stories=len({r["sid"] for r in rows}),
                systems=res, per_template=per_tmpl, hn_breakdown=breakdown,
                deterministic_templates=deterministic), rows


# ---------------------------------------------------------------------------
def eval_minimal_pairs(rev_rows, vis_pairs):
    by = {(r["sid"], r["tmpl"]): r for r in rev_rows}
    sids = sorted({r["sid"] for r in rev_rows})
    systems = ["salience"] + REV_MODES
    out = {}
    for name, (ta, tb) in bench.REVISION_PAIRS.items():
        out[name] = {s: pct(mean(by[(i, ta)][s] == by[(i, ta)]["gold"] and by[(i, tb)][s] == by[(i, tb)]["gold"]
                                 for i in sids)) for s in systems}
        out[name]["n_pairs"] = len(sids)
    facts, qs = [], []
    for k, p in enumerate(vis_pairs):
        for side in "ab":
            facts += p[side]["facts"]
            qs.append((f"vp{k}{side}", p[side]["goal"]))
    o = run_queries(facts, qs)
    full = [o[f"vp{k}a"] == p["a"]["gold"] and o[f"vp{k}b"] == p["b"]["gold"] for k, p in enumerate(vis_pairs)]
    omni = [p["a"]["world"] == p["a"]["gold"] and p["b"]["world"] == p["b"]["gold"] for p in vis_pairs]
    out["visibility_flip"] = dict(full=pct(mean(full)), omniscient=pct(mean(omni)), n_pairs=len(vis_pairs))
    return out


# ---------------------------------------------------------------------------
def eval_audit(items):
    qs = []
    meta = {}
    for it in items:
        for c in it.claims:
            for m in AUDIT_MODES:
                qs.append((f"{c['id']}|{m}", f"verify({m},{it.cid},{c['claim']})"))
            meta[c["id"]] = c
    out = run_queries([f for it in items for f in it.facts], qs)
    rows = []
    for cid, c in meta.items():
        r = dict(id=cid, etype=c["etype"], valid=c["valid"], claim=c["claim"],
                 answer_only="accepted" if c["answer_correct"] else "rejected")
        for m in AUDIT_MODES:
            r[m] = out[f"{cid}|{m}"]
        rows.append(r)
    systems = ["answer_only"] + AUDIT_MODES
    summary = {}
    for s in systems:
        valid = [r for r in rows if r["valid"]]
        invalid = [r for r in rows if not r["valid"]]
        acc_valid = mean(r[s] == "accepted" for r in valid)
        rej_invalid = mean(r[s] != "accepted" for r in invalid)
        accepted = [r for r in rows if r[s] == "accepted"]
        leak = mean(not r["valid"] for r in accepted) if accepted else 0.0
        summary[s] = dict(valid_accept=pct(acc_valid), invalid_reject=pct(rej_invalid),
                          balanced_acc=pct((acc_valid + rej_invalid) / 2),
                          unsupported_among_accepted=pct(leak), n_valid=len(valid), n_invalid=len(invalid))
    per_type = {}
    for et in sorted({r["etype"] for r in rows}):
        sel = [r for r in rows if r["etype"] == et]
        v = sel[0]["valid"]
        per_type[et] = dict(valid=v, n=len(sel), **{
            s: pct(mean((r[s] == "accepted") if v else (r[s] != "accepted") for r in sel)) for s in systems})
    return dict(summary=summary, per_error_type=per_type), rows


# ---------------------------------------------------------------------------
def eval_order_invariance(items, rng):
    facts = [f for it in items for f in it.facts]
    qs = [(it.cid, f"revise(full,{it.queries[0]['goal']})") for it in items if it.kind == "revision"]
    qs += [(q["id"], q["goal"]) for it in items if it.kind == "belief" for q in it.queries]
    base = run_queries(facts, qs)
    shuffled = facts[:]
    rng.shuffle(shuffled)
    perm = run_queries(shuffled, qs)
    same = mean(base[i] == perm[i] for i, _ in qs)
    # report-order swap: the same two reports received in the opposite order
    swaps = [t for t in ("pos_priority", "susp_competing", "ret_indep_support")]
    sw_items = [bench.revision_item(9000 + k, t, False, swap_reports=s)
                for k in range(20) for t in swaps for s in (False, True)]
    o = run_queries([f for it in sw_items for f in it.facts],
                    [(it.cid, f"revise(full,{it.queries[0]['goal']})") for it in sw_items])
    pairs = [(o[f"r{9000 + k}_{t}"], o[f"r{9000 + k}_{t}_s"]) for k in range(20) for t in swaps]
    return dict(fact_permutation_identical=pct(same), n_queries=len(qs),
                report_swap_identical=pct(mean(a == b for a, b in pairs)), n_swap_pairs=len(pairs))


# ---------------------------------------------------------------------------
def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stories", type=int, default=200)
    ap.add_argument("--belief-cases", type=int, default=400)
    ap.add_argument("--motive-cases", type=int, default=300)
    ap.add_argument("--vis-pairs", type=int, default=200)
    ap.add_argument("--qq-reps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    T = {}
    M = dict(config=vars(args))

    t = time.time()
    M["supplied_code"] = check_supplied_code()
    M["unit_tests"] = run_unit_tests()
    T["checks"] = time.time() - t

    t = time.time()
    b_items = bench.build_belief_items(rng, args.belief_cases)
    M["belief"], b_rows = eval_beliefs(b_items)
    write_csv(RES / "belief_queries.csv", b_rows)
    T["belief"] = time.time() - t

    t = time.time()
    rev_clean = bench.build_revision_items(args.stories, distractor=False)
    rev_dist = bench.build_revision_items(args.stories, distractor=True)
    M["revision_clean"], rc_rows = eval_revision(rev_clean, "clean")
    M["revision_distractor"], rd_rows = eval_revision(rev_dist, "distractor")
    write_csv(RES / "revision_items.csv", rc_rows + rd_rows)
    T["revision"] = time.time() - t

    t = time.time()
    vis_pairs = bench.build_visibility_pairs(rng, args.vis_pairs)
    M["minimal_pairs"] = eval_minimal_pairs(rc_rows, vis_pairs)
    T["pairs"] = time.time() - t

    t = time.time()
    m_items = bench.build_motive_items(rng, args.motive_cases)
    M["audit"], a_rows = eval_audit(b_items + rev_clean + m_items)
    write_csv(RES / "audit_claims.csv", a_rows)
    T["audit"] = time.time() - t

    t = time.time()
    M["order_invariance"] = eval_order_invariance(b_items[:150] + rev_clean[: 21 * 60], rng)
    T["order"] = time.time() - t

    t = time.time()
    qq = qq_models.recovery_study(seed=args.seed, reps=args.qq_reps)
    write_csv(RES / "qq_recovery.csv", qq)
    M["qq_recovery"] = {
        gen: dict(selected_correct=pct(mean(r["selected"] == gen for r in qq if r["generator"] == gen)),
                  mean_abs_qq_true=round(mean(abs(r["qq_true"]) for r in qq if r["generator"] == gen), 4),
                  mean_abs_qq_empirical=round(mean(abs(r["qq_emp"]) for r in qq if r["generator"] == gen), 4),
                  mean_nll_quantum=round(mean(r["nll_quantum"] for r in qq if r["generator"] == gen), 4),
                  mean_nll_classical=round(mean(r["nll_classical"] for r in qq if r["generator"] == gen), 4))
        for gen in ("quantum", "classical")}
    T["qq"] = time.time() - t
    M["timing_s"] = {k: round(v, 1) for k, v in T.items()}

    (RES / "metrics.json").write_text(json.dumps(M, indent=2))
    print(json.dumps(M["timing_s"]))


if __name__ == "__main__":
    main()
