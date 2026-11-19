# MetaPCR mental-state verifier — evaluation report

All numbers below were produced by `python3 python/run_eval.py` (seed 7) on the code in this repository. Nothing here is copied from the paper.

## 0. What this evaluation is, and is not

* **It is** a conformance-and-ablation study of an executable implementation of the paper's formal fragment: lookbacks (Sec. 5, Eqs. 3–4, Prop. 1), revision axioms A1–A5 and the transition rule (Sec. 7, Eqs. 5–10), counter-abduction, cross-logic bridges, applied-ToM prediction (Eq. 11), letter/purpose coordinates (Sec. 4, Eq. 2), versioned agreement (Sec. 8, Eq. 12) and the QQ / sequential-model analysis (Sec. 9).
* Items are generated from that fragment. Gold labels come from sources independent of the Prolog verifier: a sequential state register (belief items), the outcome the paper states for each evidence pattern (revision templates), and a separate brute-force SAT checker in Python (motive items).
* **It is not** an LLM benchmark study. No LLM was called and no MuSeToM, SimpleToM, KaBLE, ImplicatureX, TactfulToM or TrajToM data was used. **The paper's Tables 2–11 are not reproduced here.** Baselines are rule-based reasoners that each implement one failure mode the paper attributes to LLMs; they are not stand-ins for any model's accuracy. `python/verify_llm_outputs.py` is the hook for scoring real LLM outputs with the same verifier.
* The full verifier scores 100% on the synthetic suites by design: the suites test that the implementation does what the axioms say, and how much each component contributes. Ablation percentages depend on the template mix and are not effect-size estimates.

## 1. Audit of the supplied Prolog files

Running `run_demo` from the supplied `tom_scenarios.pl` prints `=== 1. FALSE BELIEF & TESTIMONY REVISION (JAR VIGNETTE) ===` and then fails (exit code 1). Defects found:

1. **Module scoping.** `metapcr_tom` declares `event/5`, `visible/3`, … as its own multifile predicates, but the scenario file asserts them in `user`. Every module query sees zero facts, so `world_state/3` fails on the first call.
2. **Testimony is shadowed.** With scoping patched, `revise_belief(karen, jar, 4, R)` returns `replace(tea)`. The first clause selects Karen's own stale observation and cuts, so Max's trusted testimony is never consulted. The paper's answer is `replace(coffee)`.
3. **Counter-abduction is vacuous.** Context conditions are checked with `call/1` against an empty context. `sincere_error` (empty context) is therefore always 'admissible', and no consistency test against the case theory exists. The abductive bridge's guard `Hyp =.. [_|_]` always succeeds, so it blocks nothing.
4. **The hard negative is not encoded.** Carlos's flood cue and the rule F → (O ∨ X) are absent. `retain(closed)` at t=6 follows from having no evidence at all, not from the countermodel of Eq. (10).
5. A2–A5 (entailment tests, warrant priorities, undercut vs. exclusion, completions), Eq. 2, Eq. 11 and Eq. 12 are not implemented.

## 2. Worked examples from the paper (unit tests)

`tests/test_paper.pl`: **50 / 50 tests pass**. Every test asserts the outcome stated in the paper's text:

| Section | Checked outcomes |
|---|---|
| 5.1–5.2 Lookbacks | Fig. 8 Karen → `unknown`; hidden refill → false belief `tea` with lookback(e1) while world = `coffee`; knowledge blocked; visibility flip changes belief, world unchanged; A5 conflicting vs. agreeing completions; nested B_Max B_Karen = tea, unresolved without Max's evidence of her absence; right answer with invalid route rejected; world→belief leakage rejected (accepted with bridges off) |
| 7.2 Valve | hard negative retains `closed` with countermodel {flood, alt_route, closed} (Eq. 10); calibrated reading → replace(open); another character's reading / reading after cutoff → retain; reading enters a later proof; retraction → suspend; no-CA ablation wrongly replaces |
| 8.1 Testimony | trusted report → replace(coffee); untrusted → retain(tea) |
| 7.3 Eq. 11 | prediction from certified belief verified; world-state substitution rejected |
| 4 Leash (Table 1) | all four (L, S, A) rows; carried puppy (1,0,0)/(0,0,1); approach flip D ⊕ (1−A) for all cases; invented exemption flagged as missing source |
| App. A Anamur | T_fuel ∪ {C, ¬P} ⊭ S and ⊭ F (countermodel with X); F conditional on [S]; F grounded once ¬X is verified; face_saving only *possible* with rivals {close_conversation, sincere_error}; adopting the customer's account defeats sincere_error; categorical attribution rejected |
| 8 Agreement (Eq. 12) | verified at v1; objection reopens; revision to v2 needs fresh acceptance while 'matching choices' still holds; verified at v2; withdrawal re-opens; matching choices on an invalid proof ≠ agreement |

## 3. Belief tracking with lookbacks (Section 5, Proposition 1)

400 random event logs (2–6 events, 3 agents, 2 objects; access yes/no/open with p_open = 0.1; priors for 30% of agent–object pairs); 9240 queries. Gold = independent sequential observation register, run over every admissible completion of open access.

**Proposition 1 check:** lookback answers agree with the register on **100.0%** of queries.

| System | true_belief (n=2342) | false_belief (n=825) | unknown (n=1193) | unresolved (n=260) | ALL_BELIEF (n=4620) |
|---|---|---|---|---|---|
| MetaPCR (full) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| No A1 scoping (omniscient evidence) | 100.0 | 0.0 | 67.1 | 0.0 | 68.0 |
| Visibility-only access | 99.7 | 79.4 | 89.4 | 0.0 | 87.8 |

Paired cluster bootstrap over event logs (10,000 resamples), MetaPCR minus baseline on all belief queries: No A1 scoping (omniscient evidence): +32.0 pp, 95% CI [30.6, 33.4], p ≤ 0.0001; Visibility-only access: +12.2 pp, 95% CI [11.1, 13.3], p ≤ 0.0001.

## 4. Belief revision (Section 7; MuSeToM-style templates)

21 evidence templates × 200 stories, clean and distractor (4200 items each). The distractor setting adds an irrelevant cue, an unseen assignment to the queried object by a third agent, and a seen assignment to a different object. Every template is deterministic, so each system scores 0 or 100 per template (verified: True). No confidence intervals are reported because replicated stories add no sampling variance.

**Clean setting**

| System | Acc. | TPR | TNR-h | TNR-e | Det. acc | Bel. acc | Pos–HN | Pos–EN | Suspend | Unresolved |
|---|---|---|---|---|---|---|---|---|---|---|
| Surface-cue heuristic | 38.1 | 80.0 | 0.0 | 100.0 | 40.0 | 40.0 | 0.0 | 100.0 | 33.3 | 0.0 |
| No A1 scoping (omniscient evidence) | 76.2 | 100.0 | 50.0 | 100.0 | 73.3 | 73.3 | 100.0 | 100.0 | 100.0 | 0.0 |
| Monotone (no undercut/suspension) | 85.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0 |
| MetaPCR w/o counter-abduction | 81.0 | 100.0 | 50.0 | 100.0 | 73.3 | 73.3 | 0.0 | 100.0 | 100.0 | 100.0 |
| MetaPCR (full) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

**Distractor setting**

| System | Acc. | TPR | TNR-h | TNR-e | Det. acc | Bel. acc | Pos–HN | Pos–EN | Suspend | Unresolved |
|---|---|---|---|---|---|---|---|---|---|---|
| Surface-cue heuristic | 23.8 | 100.0 | 0.0 | 0.0 | 33.3 | 33.3 | 0.0 | 0.0 | 0.0 | 0.0 |
| No A1 scoping (omniscient evidence) | 19.0 | 100.0 | 0.0 | 0.0 | 33.3 | 26.7 | 0.0 | 0.0 | 0.0 | 0.0 |
| Monotone (no undercut/suspension) | 85.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 100.0 |
| MetaPCR w/o counter-abduction | 81.0 | 100.0 | 50.0 | 100.0 | 73.3 | 73.3 | 0.0 | 100.0 | 100.0 | 100.0 |
| MetaPCR (full) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

Hard-negative response breakdown, clean setting (cf. the right block of the paper's Table 9):

| System | Prior retained | Replaced | Suspended | Other |
|---|---|---|---|---|
| Surface-cue heuristic | 0.0 | 100.0 | 0.0 | 0.0 |
| No A1 scoping (omniscient evidence) | 50.0 | 50.0 | 0.0 | 0.0 |
| Monotone (no undercut/suspension) | 100.0 | 0.0 | 0.0 | 0.0 |
| MetaPCR w/o counter-abduction | 50.0 | 50.0 | 0.0 | 0.0 |
| MetaPCR (full) | 100.0 | 0.0 | 0.0 | 0.0 |

Per-template accuracy, clean / distractor (shows exactly which component each template exercises):

| Template | Surface cue | No A1 | Monotone | No CA | Full |
|---|---|---|---|---|---|
| pos_reading | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| pos_event | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| pos_testimony | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| pos_exclusion | 0 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| pos_priority | 100 / 100 | 100 / 0 | 100 / 100 | 100 / 100 | 100 / 100 |
| hn_effect | 0 / 0 | 100 / 0 | 100 / 100 | 0 / 0 | 100 / 100 |
| hn_chain | 0 / 0 | 100 / 0 | 100 / 100 | 0 / 0 | 100 / 100 |
| hn_untrusted | 0 / 0 | 0 / 0 | 100 / 100 | 100 / 100 | 100 / 100 |
| hn_other_agent | 0 / 0 | 0 / 0 | 100 / 100 | 100 / 100 | 100 / 100 |
| hn_late | 0 / 0 | 0 / 0 | 100 / 100 | 100 / 100 | 100 / 100 |
| hn_referent | 0 / 0 | 100 / 0 | 100 / 100 | 0 / 0 | 100 / 100 |
| hn_uncalibrated | 0 / 0 | 100 / 0 | 100 / 100 | 0 / 0 | 100 / 100 |
| hn_unseen_event | 0 / 0 | 0 / 0 | 100 / 100 | 100 / 100 | 100 / 100 |
| en_irrelevant | 100 / 0 | 100 / 0 | 100 / 100 | 100 / 100 | 100 / 100 |
| en_other_object | 100 / 0 | 100 / 0 | 100 / 100 | 100 / 100 | 100 / 100 |
| susp_retraction | 100 / 0 | 100 / 0 | 0 / 0 | 100 / 100 | 100 / 100 |
| susp_competing | 0 / 0 | 100 / 0 | 0 / 0 | 100 / 100 | 100 / 100 |
| susp_exclusion3 | 0 / 0 | 100 / 0 | 0 / 0 | 100 / 100 | 100 / 100 |
| ret_indep_support | 0 / 0 | 100 / 0 | 100 / 100 | 100 / 100 | 100 / 100 |
| unres_open | 0 / 0 | 0 / 0 | 100 / 100 | 100 / 100 | 100 / 100 |
| ret_open_same | 100 / 0 | 100 / 0 | 100 / 100 | 100 / 100 | 100 / 100 |

## 5. Minimal-pair flip consistency (cf. Table 6)

Pairs differ in one epistemic parameter with the world event fixed. A pair scores only if both members are correct.

| Contrast | Surface cue | No A1 | Monotone | No CA | Full |
|---|---|---|---|---|---|
| receipt cutoff (n=200) | 0.0 | 0.0 | 100.0 | 100.0 | 100.0 |
| referent swap (n=200) | 0.0 | 100.0 | 100.0 | 0.0 | 100.0 |
| cue sufficiency (n=200) | 0.0 | 100.0 | 100.0 | 0.0 | 100.0 |
| testimony warrant (n=200) | 0.0 | 0.0 | 100.0 | 100.0 | 100.0 |
| access to reading (n=200) | 0.0 | 0.0 | 100.0 | 100.0 | 100.0 |
| visibility flip (belief logs, n=200) | — | 0.0 | — | — | 100.0 |

## 6. Auditing proposed claims (bridges and counter-abduction)

19832 typed claims (15226 valid, 4606 invalid) drawn from the belief, revision and motive suites. Each invalid claim carries one error of a kind the paper describes, and each claim names its route as well as its answer. The *answer-only checker* accepts a claim exactly when its final answer equals the gold answer. 'Unsupported among accepted' is the share of accepted claims that are invalid (cf. 'Leak.' in Table 5).

| Verifier | Valid accepted | Invalid rejected | Balanced acc. | Unsupported among accepted |
|---|---|---|---|---|
| Answer-only checker | 100.0 | 94.1 | 97.1 | 1.7 |
| Native solvers only | 100.0 | 12.4 | 56.2 | 21.0 |
| MetaPCR w/o bridge checks | 100.0 | 61.2 | 80.6 | 10.5 |
| MetaPCR w/o counter-abduction | 100.0 | 59.9 | 79.9 | 10.8 |
| MetaPCR (full) | 100.0 | 100.0 | 100.0 | 0.0 |

Rejection rate by error type (acceptance rate for valid types):

| Claim type (✓ = valid) | n | Answer-only | Native | No bridge | No CA | Full |
|---|---|---|---|---|---|---|
| abductive_promotion | 400 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| ignored_competing_warrant | 200 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| ignored_undercut | 200 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| inadmissible_motive | 434 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| knowledge_from_false_belief | 459 | 100.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| motive_promotion_undischarged | 77 | 100.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| motive_promotion_with_rivals | 448 | 100.0 | 0.0 | 100.0 | 89.3 | 100.0 |
| other_agents_evidence | 200 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| post_cutoff_evidence | 200 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| testimony_as_fact | 200 | 100.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| true_answer_inaccessible_route | 135 | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| true_answer_world_route | 135 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| unchecked_rival_warrant | 200 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| unlicensed_reading | 200 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |
| valid_belief ✓ | 4360 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| valid_categorical_motive ✓ | 16 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| valid_explanation ✓ | 200 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| valid_inertia ✓ | 400 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| valid_knowledge ✓ | 2342 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| valid_possible_motive ✓ | 541 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| valid_prediction ✓ | 3167 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| valid_testimony ✓ | 200 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| valid_transition ✓ | 4000 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| world_leak_wrong_value | 459 | 100.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| world_substituted_prediction | 459 | 100.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| wrong_referent | 200 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 |

Reading the table:

* The answer-only checker misses only *true answers on invalid routes*, the case Section 5.1 says the audit must expose.
* Bridge checks are needed for world→belief leakage, knowledge from a false belief, world-substituted predictions, report-as-fact, and motives promoted with undischarged assumptions.
* Counter-abduction (recomputing the transition and searching for countermodels and defeaters) is needed for every belief update proposed as an explanation. Without it, a proposed replacement is accepted whenever it is *consistent* with the agent's scoped theory. That includes replacements resting on another agent's reading, a reading received after the cutoff, a reading bound to the wrong object, or an uncalibrated reading. A1 removes that evidence from the theory, but the theory without it is still consistent with the replacement: consistency is not entailment. The same holds for ignored undercutters and competing warrants.
* The native checkers alone catch citations of an event the agent could not observe, inadmissible motives, and wrong final answers.

## 7. Order invariance of verified outputs (Section 9)

* Random permutation of all case facts (presentation order): **100.0%** of 4728 belief and revision answers unchanged.
* Two reports received in the opposite order within the same window (priority, competing-warrant and retraction-plus-independent-support templates): **100.0%** of 60 pairs unchanged. A provisional judgment can depend on presentation order; the checked transition depends only on the evidence set and its chronology.

## 8. Quantum-like vs. classical sequential models (Section 9): model-recovery check

This section uses synthetic data from known generators. It does not test LLM judgments. For each generator: 40 random parameter draws, 600 training and 600 held-out episodes per order. Both models are fitted by maximum likelihood and selected by held-out NLL.

| Generator | Correct model selected (%) | |ΔQQ| true | |ΔQQ| empirical | NLL projective | NLL classical |
|---|---|---|---|---|---|
| quantum | 70.0 | 0.0 | 0.0112 | 0.7061 | 0.7099 |
| classical | 100.0 | 0.2808 | 0.2838 | 1.1967 | 1.0338 |

The 6-parameter classical chain fits projective data almost as well as the true 3-parameter model. Held-out NLL therefore recovers the projective generator in only 70.0% of draws at this sample size, against 100.0% for the classical generator. The mean empirical |ΔQQ| separates the two generators more clearly (0.0112 vs. 0.2838). This supports the paper's caution that classical transition models can also satisfy the QQ equality, and that discriminating the models requires both held-out prediction and tests of each model's stated constraints.

## 9. What would be needed to reproduce the paper's Tables 2–11

Tables 2–11 report LLM results on external benchmarks (GPT-OSS-120B, GPT-5.2, Qwen3-72B, Llama-4-Scout, Claude-4.5-Sonnet; MuSeToM, SimpleToM, KaBLE, ImplicatureX, TactfulToM) plus a blinded human audit. None of these can be produced from the supplied files: the original Prolog does not run, and there is no LLM-calling, extraction or scoring code. To obtain real numbers for those tables:

1. Freeze the dev/held-out manifests (the paper's Section 10.2 refers to a 'frozen manifest protocol in Section 10.1' that the text never defines).
2. For each backbone and prompting condition, log raw outputs, then extract typed claims in the format accepted by `python/verify_llm_outputs.py`.
3. Encode each benchmark item as a case record (`prolog/schema.pl`). This grounding step is where the paper locates 41% of residual errors, and it needs its own validation.
4. Score with the verifier in all four modes and compute the paper's metrics from the logged statuses.

**Consistency issue found in the manuscript.** Tables 3 and 10 report the same held-out SimpleToM and KaBLE metrics for the same systems with different values. Examples: SimpleToM attribution, MetaPCR (Full), 95.1 vs. 95.3; Rules in prompt 91.1 vs. 91.0; No-CA 93.4 vs. 93.5; KaBLE first-person, No-CA, 81.3 vs. 81.9. Numbers from a single logged run would match.

## 10. Reproduce

```
swipl -g run_tests -t halt prolog/metapcr.pl scenarios/paper_cases.pl tests/test_paper.pl
python3 python/run_eval.py --stories 200 --belief-cases 400 --motive-cases 300 --vis-pairs 200 --qq-reps 40 --seed 7
python3 python/make_report.py
```

Runtime (s): {'checks': 0.1, 'belief': 0.7, 'revision': 18.3, 'pairs': 0.2, 'audit': 17.7, 'order': 1.7, 'qq': 28.3}
