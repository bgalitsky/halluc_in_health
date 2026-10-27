# Hall2Invent evaluation code

Evaluation code for *Explainable Computational Invention for Chemical Process Design and Optimization* (Galitsky and Kuznetsov, Processes submission, version of 27 October 2026). It implements every quantity the paper defines for evaluation:
- the formal decision model of Sections 4–7
- the exact worked example of Section 10
- the candidate metrics of Section 13.3
- the question-level endpoints and inference of Section 14

It also includes an audit of the values the manuscript reports.

The code scores observed, linked study records. The public `generate_method_ledger.py` and `ledger_composer.py` construct rows from fixed constants. The paper itself says these are not observations, so they must not be used as input.

## Quick start

```bash
pip install numpy                       # only dependency, Python 3.10+
python run_evaluation.py dataset --json halluc2invention_1000_with_answers.json
python run_evaluation.py worked-example # Section 10.1, exact fractions
python run_evaluation.py check-reported # audit of reported Section 14 values
python run_evaluation.py synth --data data/          # synthetic inputs (NOT study results)
python run_evaluation.py all --data data/ --out results/   # ~2 min at B=10,000 / 100,000 perms
python tests/test_eval.py
```

## Paper → code

| Paper | Code |
|---|---|
| Eqs. 1–3: shared core, anchor (max core weight → Jaccard → fixed id), incremental/novel class | `fca.select_anchor`, `fca.classify` |
| Eq. 4: supported-concept novelty, s_min = max{1, ⌈ρ_min·\|K\|⌉}, empty-extent bottom excluded | `fca.novelty_fca`, `fca.s_min_from_rho` |
| Eq. 5: implication-deviation score | `fca.implication_deviation` |
| Eqs. 6–8: three-valued hard constraints, soft objective, exact core-preserving residual search | `fca.all_hard_pass`, `fca.soft_objective`, `fca.residual_search` |
| Eq. 9: novelty-dependent evidence threshold | `fca.evidence_policy` |
| Eq. 12: process-risk index | `fca.risk_index` |
| Section 10.1, Tables 2–3: reproduced exactly | `worked_example.run`, `check` |
| Eqs. 13–21: CSR, CN, FNR + AuditCoverage, CPR, RRS, ASR, VB, Brier, ECE, expert utility | `candidate_metrics.*` |
| Section 14.3, Eqs. 22–27: character-level detection F1, repair success, HIY, residual errors, unsafe promotion (candidate and question level), effort | `endpoints.*` |
| Section 14.5: chemical-sector tables | `--sector chemical` (default) |
| Section 14.6: question-cluster percentile bootstrap (B = 10,000, seed 72941), paired randomization test (100,000 within-question label swaps, (b+1)/(B+1)), Holm over a declared family | `stats.*`, `--family` |
| Section 14.2: reasoning-error share with question-block bootstrap | `stats.cluster_share` |
| Section 14.8: 2×2 factorial (core preservation × counter-abduction), power for the protocol's target | `factorial.*` |
| Section 14.9: question-disjoint 20/80 split, logistic calibration, Brier (trace- and question-weighted), AUROC, calibration intercept and slope, ECE, robustness sweeps | `calibration.*` |
| Sections 14.1, 14.2, 14.10, Tables 4–6: dataset checksum, population flow, gate consistency | `accounting.*` |

Input formats are documented in `hall2invent_eval/records.py`. The synthetic `data/` folder contains a worked example of every file.

