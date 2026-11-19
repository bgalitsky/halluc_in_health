# MetaPCR for mental-state reasoning — executable implementation

Code accompanying *"Logical validation makes reasoning about mental states faithful"* (Galitsky).
SWI-Prolog native checkers plus a Python evaluation harness.

## Layout

```
prolog/
  logic.pl            finite propositional checker: SAT, Ent (Eq. 6), countermodels
  schema.pl           case-scoped evidence record (Section 3)
  epistemic.pl        world-state branch; access, binding and answer lookbacks (Eqs. 3-4);
                      A5 completions; knowledge; nested beliefs (Section 5)
  revision.pl         axioms A1-A5 and transition R_q (Eq. 9); ablation modes
  abduction.pl        abduction, counter-abduction, conditional entailment F[{S}] (App. A)
  legal_agreement.pl  letter/purpose verdicts and (D,A,P) coordinates (Eq. 2);
                      verified agreement over versioned records (Eq. 12)
  verifier.pl         typed claim checking with cross-logic bridges, Eq. 11 prediction;
                      modes full | no_ca | no_bridge | native
  metapcr.pl          loader
  runner.pl           batch query runner used by Python
scenarios/paper_cases.pl   every worked example in the paper
tests/test_paper.pl        50 unit tests (outcomes stated in the paper)
python/
  bench.py            controlled benchmark generator + independent reference/gold
  run_eval.py         full evaluation -> results/metrics.json, CSVs
  make_report.py      results/REPORT.md
  qq_models.py        projective vs classical sequential models, QQ residual (Section 9)
  verify_llm_outputs.py  score typed claims extracted from real LLM answers
  prolog.py           Python <-> SWI-Prolog bridge
original/             the supplied files, unchanged (they do not run; see REPORT §1)
examples/claims_example.jsonl
results/              REPORT.md, metrics.json, per-item CSVs
```

## Requirements
SWI-Prolog ≥ 9.0; Python ≥ 3.10 with numpy and scipy.

## Run

```bash
swipl -g run_tests -t halt prolog/metapcr.pl scenarios/paper_cases.pl tests/test_paper.pl
python3 python/run_eval.py      # ~1 min
python3 python/make_report.py
```

Interactive use:
```prolog
$ swipl prolog/metapcr.pl scenarios/paper_cases.pl
?- belief(jar, karen, jar, 3, R).
R = certified(tea, [lookback(e1)]).
?- revise(valve_hn, carlos, water_valve, 1, 10, Out, Cert).
Out = retain(closed), ...
?- verify(full, valve_hn, revised(carlos, water_valve, 1, 10, replace(open), abduce(open)), S, C).
S = refuted(transition(retain(closed))),
C = cert(counter_abduction, countermodel(not(v(water_valve,open)), [alt_route, flood, v(water_valve,closed)]), ...).
```

## Scoring real LLM outputs
Encode each benchmark item as case facts (see `prolog/schema.pl`), extract typed claims from model
answers (formats in the docstring of `python/verify_llm_outputs.py`), then:
```bash
python3 python/verify_llm_outputs.py --facts my_cases.pl --claims claims.jsonl \
    --out verified.jsonl --modes full,no_ca,no_bridge,native
```

## Modelling choices not fixed by the paper
* Priorities: strict support = ∞; trusted testimony = 5; declared warrants carry their own priority.
* A trusted report supersedes an observation only if it concerns a later event (event time vs. receipt time are kept separate).
* Absence of access is closed-world over the encoded channels; `access_open/3` marks fields the record leaves open (A5).
* Nested beliefs: Outer knows Inner's access to an event when Outer could see Inner at that time or Inner was the actor; otherwise the field is open.
* The `no_ca` ablation promotes any value that shares a domain rule with an established observation and is consistent with T. The `omniscient` ablation drops A1 scoping; `monotonic` ignores undercutters and never suspends.
