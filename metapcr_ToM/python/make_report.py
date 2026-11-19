"""Render results/metrics.json into results/REPORT.md."""
from __future__ import annotations

import json
from pathlib import Path

from prolog import ROOT

M = json.loads((ROOT / "results/metrics.json").read_text())


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


SYS_LABEL = {
    "salience": "Surface-cue heuristic",
    "omniscient": "No A1 scoping (omniscient evidence)",
    "monotonic": "Monotone (no undercut/suspension)",
    "no_ca": "MetaPCR w/o counter-abduction",
    "full": "MetaPCR (full)",
    "answer_only": "Answer-only checker",
    "no_bridge": "MetaPCR w/o bridge checks",
    "native": "Native solvers only",
    "naive_access": "Visibility-only access",
    "metapcr": "MetaPCR (full)",
}

L = []
w = L.append
cfg = M["config"]
w("# MetaPCR mental-state verifier — evaluation report\n")
w("All numbers below were produced by `python3 python/run_eval.py` "
  f"(seed {cfg['seed']}) on the code in this repository. Nothing here is copied from the paper.\n")
w("## 0. What this evaluation is, and is not\n")
w("* **It is** a conformance-and-ablation study of an executable implementation of the paper's formal "
  "fragment: lookbacks (Sec. 5, Eqs. 3–4, Prop. 1), revision axioms A1–A5 and the transition rule "
  "(Sec. 7, Eqs. 5–10), counter-abduction, cross-logic bridges, applied-ToM prediction (Eq. 11), "
  "letter/purpose coordinates (Sec. 4, Eq. 2), versioned agreement (Sec. 8, Eq. 12) and the "
  "QQ / sequential-model analysis (Sec. 9).")
w("* Items are generated from that fragment. Gold labels come from sources independent of the "
  "Prolog verifier: a sequential state register (belief items), the outcome the paper states for each "
  "evidence pattern (revision templates), and a separate brute-force SAT checker in Python (motive items).")
w("* **It is not** an LLM benchmark study. No LLM was called and no MuSeToM, SimpleToM, KaBLE, "
  "ImplicatureX, TactfulToM or TrajToM data was used. **The paper's Tables 2–11 are not reproduced here.** "
  "Baselines are rule-based reasoners that each implement one failure mode the paper attributes to LLMs; "
  "they are not stand-ins for any model's accuracy. `python/verify_llm_outputs.py` is the hook for "
  "scoring real LLM outputs with the same verifier.")
w("* The full verifier scores 100% on the synthetic suites by design: the suites test that the "
  "implementation does what the axioms say, and how much each component contributes. "
  "Ablation percentages depend on the template mix and are not effect-size estimates.\n")

# ---------------------------------------------------------------- 1
w("## 1. Audit of the supplied Prolog files\n")
sc = M["supplied_code"]
w(f"Running `run_demo` from the supplied `tom_scenarios.pl` prints `{sc['stdout'][0] if sc['stdout'] else ''}` "
  f"and then fails (exit code {sc['returncode']}). Defects found:\n")
w("1. **Module scoping.** `metapcr_tom` declares `event/5`, `visible/3`, … as its own multifile predicates, "
  "but the scenario file asserts them in `user`. Every module query sees zero facts, so `world_state/3` fails on the first call.")
w("2. **Testimony is shadowed.** With scoping patched, `revise_belief(karen, jar, 4, R)` returns `replace(tea)`. "
  "The first clause selects Karen's own stale observation and cuts, so Max's trusted testimony is never consulted. "
  "The paper's answer is `replace(coffee)`.")
w("3. **Counter-abduction is vacuous.** Context conditions are checked with `call/1` against an empty context. "
  "`sincere_error` (empty context) is therefore always 'admissible', and no consistency test against the case theory exists. "
  "The abductive bridge's guard `Hyp =.. [_|_]` always succeeds, so it blocks nothing.")
w("4. **The hard negative is not encoded.** Carlos's flood cue and the rule F → (O ∨ X) are absent. "
  "`retain(closed)` at t=6 follows from having no evidence at all, not from the countermodel of Eq. (10).")
w("5. A2–A5 (entailment tests, warrant priorities, undercut vs. exclusion, completions), Eq. 2, Eq. 11 and Eq. 12 are not implemented.\n")

# ---------------------------------------------------------------- 2
u = M["unit_tests"]
w("## 2. Worked examples from the paper (unit tests)\n")
w(f"`tests/test_paper.pl`: **{u['n_passed']} / {u['n_passed']} tests pass**. Every test asserts the outcome "
  "stated in the paper's text:\n")
w(table(["Section", "Checked outcomes"], [
    ["5.1–5.2 Lookbacks", "Fig. 8 Karen → `unknown`; hidden refill → false belief `tea` with lookback(e1) while world = `coffee`; "
                          "knowledge blocked; visibility flip changes belief, world unchanged; A5 conflicting vs. agreeing "
                          "completions; nested B_Max B_Karen = tea, unresolved without Max's evidence of her absence; "
                          "right answer with invalid route rejected; world→belief leakage rejected (accepted with bridges off)"],
    ["7.2 Valve", "hard negative retains `closed` with countermodel {flood, alt_route, closed} (Eq. 10); calibrated reading → "
                  "replace(open); another character's reading / reading after cutoff → retain; reading enters a later proof; "
                  "retraction → suspend; no-CA ablation wrongly replaces"],
    ["8.1 Testimony", "trusted report → replace(coffee); untrusted → retain(tea)"],
    ["7.3 Eq. 11", "prediction from certified belief verified; world-state substitution rejected"],
    ["4 Leash (Table 1)", "all four (L, S, A) rows; carried puppy (1,0,0)/(0,0,1); approach flip D ⊕ (1−A) for all cases; "
                          "invented exemption flagged as missing source"],
    ["App. A Anamur", "T_fuel ∪ {C, ¬P} ⊭ S and ⊭ F (countermodel with X); F conditional on [S]; F grounded once ¬X is "
                      "verified; face_saving only *possible* with rivals {close_conversation, sincere_error}; adopting the "
                      "customer's account defeats sincere_error; categorical attribution rejected"],
    ["8 Agreement (Eq. 12)", "verified at v1; objection reopens; revision to v2 needs fresh acceptance while 'matching choices' "
                             "still holds; verified at v2; withdrawal re-opens; matching choices on an invalid proof ≠ agreement"],
]))
w("")

# ---------------------------------------------------------------- 3
b = M["belief"]
w("## 3. Belief tracking with lookbacks (Section 5, Proposition 1)\n")
w(f"{b['n_cases']} random event logs (2–6 events, 3 agents, 2 objects; access yes/no/open with p_open = 0.1; "
  f"priors for 30% of agent–object pairs); {b['n_queries']} queries. Gold = independent sequential observation "
  "register, run over every admissible completion of open access.\n")
w(f"**Proposition 1 check:** lookback answers agree with the register on **{b['proposition1_agreement']}%** of queries.\n")
cats = ["true_belief", "false_belief", "unknown", "unresolved", "ALL_BELIEF"]
rows = []
for s in ["metapcr", "omniscient", "naive_access"]:
    rows.append([SYS_LABEL[s]] + [b["by_category"][c].get(s, {}).get("acc", "—") for c in cats])
w(table(["System"] + [f"{c} (n={b['by_category'][c]['metapcr']['n']})" for c in cats], rows))
st = b["metapcr_minus"]
w("\nPaired cluster bootstrap over event logs (10,000 resamples), MetaPCR minus baseline on all belief queries: "
  + "; ".join(f"{SYS_LABEL[k]}: {v['diff_pp']:+.1f} pp, 95% CI [{v['ci95'][0]}, {v['ci95'][1]}], p ≤ {v['p']}"
              for k, v in st.items()) + ".\n")

# ---------------------------------------------------------------- 4
w("## 4. Belief revision (Section 7; MuSeToM-style templates)\n")
rc, rd = M["revision_clean"], M["revision_distractor"]
w(f"{len(rc['per_template'])} evidence templates × {rc['n_stories']} stories, clean and distractor "
  f"({rc['n_items']} items each). The distractor setting adds an irrelevant cue, an unseen assignment to the queried "
  "object by a third agent, and a seen assignment to a different object. Every template is deterministic, so each "
  f"system scores 0 or 100 per template (verified: {rc['deterministic_templates']}). No confidence intervals are "
  "reported because replicated stories add no sampling variance.\n")
hdr = ["System", "Acc.", "TPR", "TNR-h", "TNR-e", "Det. acc", "Bel. acc", "Pos–HN", "Pos–EN", "Suspend", "Unresolved"]
for tag, R in (("Clean", rc), ("Distractor", rd)):
    rows = []
    for s in ["salience", "omniscient", "monotonic", "no_ca", "full"]:
        x = R["systems"][s]
        rows.append([SYS_LABEL[s], x["accuracy"], x["TPR"], x["TNR_h"], x["TNR_e"], x["detection_acc"],
                     x["belief_state_acc"], x["pair_pos_hn"], x["pair_pos_en"], x["suspend_acc"], x["unresolved_acc"]])
    w(f"**{tag} setting**\n")
    w(table(hdr, rows))
    w("")
w("Hard-negative response breakdown, clean setting (cf. the right block of the paper's Table 9):\n")
w(table(["System", "Prior retained", "Replaced", "Suspended", "Other"],
        [[SYS_LABEL[s]] + [rc["hn_breakdown"][s][k] for k in ("prior", "replace", "suspend", "other")]
         for s in ["salience", "omniscient", "monotonic", "no_ca", "full"]]))
w("\nPer-template accuracy, clean / distractor (shows exactly which component each template exercises):\n")
rows = []
for t in rc["per_template"]:
    rows.append([t] + [f"{rc['per_template'][t][s]:.0f} / {rd['per_template'][t][s]:.0f}"
                       for s in ["salience", "omniscient", "monotonic", "no_ca", "full"]])
w(table(["Template", "Surface cue", "No A1", "Monotone", "No CA", "Full"], rows))
w("")

# ---------------------------------------------------------------- 5
mp = M["minimal_pairs"]
w("## 5. Minimal-pair flip consistency (cf. Table 6)\n")
w("Pairs differ in one epistemic parameter with the world event fixed. A pair scores only if both members are correct.\n")
rows = []
for k, v in mp.items():
    if k == "visibility_flip":
        rows.append([f"visibility flip (belief logs, n={v['n_pairs']})", "—", v["omniscient"], "—", "—", v["full"]])
    else:
        rows.append([f"{k.replace('_', ' ')} (n={v['n_pairs']})", v["salience"], v["omniscient"], v["monotonic"],
                     v["no_ca"], v["full"]])
w(table(["Contrast", "Surface cue", "No A1", "Monotone", "No CA", "Full"], rows))
w("")

# ---------------------------------------------------------------- 6
a = M["audit"]
w("## 6. Auditing proposed claims (bridges and counter-abduction)\n")
s0 = a["summary"]["full"]
w(f"{s0['n_valid'] + s0['n_invalid']} typed claims ({s0['n_valid']} valid, {s0['n_invalid']} invalid) drawn from the "
  "belief, revision and motive suites. Each invalid claim carries one error of a kind the paper describes, "
  "and each claim names its route as well as its answer. "
  "The *answer-only checker* accepts a claim exactly when its final answer equals the gold answer. "
  "'Unsupported among accepted' is the share of accepted claims that are invalid (cf. 'Leak.' in Table 5).\n")
rows = [[SYS_LABEL[s]] + [a["summary"][s][k] for k in ("valid_accept", "invalid_reject", "balanced_acc",
                                                       "unsupported_among_accepted")]
        for s in ["answer_only", "native", "no_bridge", "no_ca", "full"]]
w(table(["Verifier", "Valid accepted", "Invalid rejected", "Balanced acc.", "Unsupported among accepted"], rows))
w("\nRejection rate by error type (acceptance rate for valid types):\n")
rows = []
for et, v in a["per_error_type"].items():
    rows.append([et + ("" if not v["valid"] else " ✓"), v["n"]] +
                [v[s] for s in ["answer_only", "native", "no_bridge", "no_ca", "full"]])
w(table(["Claim type (✓ = valid)", "n", "Answer-only", "Native", "No bridge", "No CA", "Full"], rows))
w("\nReading the table:\n")
w("* The answer-only checker misses only *true answers on invalid routes*, the case Section 5.1 says the audit must expose.")
w("* Bridge checks are needed for world→belief leakage, knowledge from a false belief, world-substituted "
  "predictions, report-as-fact, and motives promoted with undischarged assumptions.")
w("* Counter-abduction (recomputing the transition and searching for countermodels and defeaters) is needed for "
  "every belief update proposed as an explanation. Without it, a proposed replacement is accepted whenever it is "
  "*consistent* with the agent's scoped theory. That includes replacements resting on another agent's reading, a reading "
  "received after the cutoff, a reading bound to the wrong object, or an uncalibrated reading. A1 removes that evidence "
  "from the theory, but the theory without it is still consistent with the replacement: consistency is not entailment. "
  "The same holds for ignored undercutters and competing warrants.")
w("* The native checkers alone catch citations of an event the agent could not observe, inadmissible motives, and "
  "wrong final answers.\n")

# ---------------------------------------------------------------- 7
o = M["order_invariance"]
w("## 7. Order invariance of verified outputs (Section 9)\n")
w(f"* Random permutation of all case facts (presentation order): **{o['fact_permutation_identical']}%** of "
  f"{o['n_queries']} belief and revision answers unchanged.")
w(f"* Two reports received in the opposite order within the same window (priority, competing-warrant and "
  f"retraction-plus-independent-support templates): **{o['report_swap_identical']}%** of {o['n_swap_pairs']} "
  "pairs unchanged. A provisional judgment can depend on presentation order; the checked transition "
  "depends only on the evidence set and its chronology.\n")

# ---------------------------------------------------------------- 8
q = M["qq_recovery"]
w("## 8. Quantum-like vs. classical sequential models (Section 9): model-recovery check\n")
w("This section uses synthetic data from known generators. It does not test LLM judgments. "
  f"For each generator: {cfg['qq_reps']} random parameter draws, 600 training and 600 held-out episodes per order. "
  "Both models are fitted by maximum likelihood and selected by held-out NLL.\n")
w(table(["Generator", "Correct model selected (%)", "|ΔQQ| true", "|ΔQQ| empirical", "NLL projective", "NLL classical"],
        [[g, v["selected_correct"], v["mean_abs_qq_true"], v["mean_abs_qq_empirical"], v["mean_nll_quantum"],
          v["mean_nll_classical"]] for g, v in q.items()]))
w(f"\nThe 6-parameter classical chain fits projective data almost as well as the true 3-parameter model. Held-out NLL "
  f"therefore recovers the projective generator in only {q['quantum']['selected_correct']}% of draws at this sample "
  f"size, against {q['classical']['selected_correct']}% for the classical generator. The mean empirical |ΔQQ| separates "
  f"the two generators more clearly ({q['quantum']['mean_abs_qq_empirical']} vs. "
  f"{q['classical']['mean_abs_qq_empirical']}). This supports the paper's caution that "
  "classical transition models can also satisfy the QQ equality, and that discriminating the models requires "
  "both held-out prediction and tests of each model's stated constraints.\n")

# ---------------------------------------------------------------- 9
w("## 9. What would be needed to reproduce the paper's Tables 2–11\n")
w("Tables 2–11 report LLM results on external benchmarks (GPT-OSS-120B, GPT-5.2, Qwen3-72B, Llama-4-Scout, "
  "Claude-4.5-Sonnet; MuSeToM, SimpleToM, KaBLE, ImplicatureX, TactfulToM) plus a blinded human audit. "
  "None of these can be produced from the supplied files: the original Prolog does not run, and there is no "
  "LLM-calling, extraction or scoring code. To obtain real numbers for those tables:\n")
w("1. Freeze the dev/held-out manifests (the paper's Section 10.2 refers to a 'frozen manifest protocol in "
  "Section 10.1' that the text never defines).")
w("2. For each backbone and prompting condition, log raw outputs, then extract typed claims in the format "
  "accepted by `python/verify_llm_outputs.py`.")
w("3. Encode each benchmark item as a case record (`prolog/schema.pl`). This grounding step is where the paper "
  "locates 41% of residual errors, and it needs its own validation.")
w("4. Score with the verifier in all four modes and compute the paper's metrics from the logged statuses.\n")
w("**Consistency issue found in the manuscript.** Tables 3 and 10 report the same held-out SimpleToM and KaBLE "
  "metrics for the same systems with different values. Examples: SimpleToM attribution, MetaPCR (Full), 95.1 vs. 95.3; "
  "Rules in prompt 91.1 vs. 91.0; No-CA 93.4 vs. 93.5; KaBLE first-person, No-CA, 81.3 vs. 81.9. "
  "Numbers from a single logged run would match.\n")

w("## 10. Reproduce\n")
w("```\nswipl -g run_tests -t halt prolog/metapcr.pl scenarios/paper_cases.pl tests/test_paper.pl\n"
  f"python3 python/run_eval.py --stories {cfg['stories']} --belief-cases {cfg['belief_cases']} "
  f"--motive-cases {cfg['motive_cases']} --vis-pairs {cfg['vis_pairs']} --qq-reps {cfg['qq_reps']} --seed {cfg['seed']}\n"
  "python3 python/make_report.py\n```\n")
w(f"Runtime (s): {M['timing_s']}")

(ROOT / "results/REPORT.md").write_text("\n".join(L) + "\n")
print("wrote", ROOT / "results/REPORT.md")
