# Goal seeking invention engine

This Python package generates and tests design hypotheses for the cases in
**Goal-Seeking Optimization — When Parameters Become Targets**. It runs offline
with no API key and no dependencies for its main workflow.

It implements inverse goal seeking, structural abduction, counter-abduction,
relative novelty, typed causal narratives, and the document's narrative score.
It invents combinations of mechanisms inside a declared design space. It does
not invent arbitrary new physical laws or certify that a combination is new in
the scientific or patent literature.

## Start here

Use Python 3.10 or newer. Unzip this package and open a terminal in its folder.

```bash
python run_demo.py
```

This runs all 30 registered examples and generates 30 new synthetic CSV datasets
with 1,000 rows each. Results go to `results/`; datasets go to `datasets/`.
The already executed demonstration is in `example_results/` and
`example_datasets/`. Start with `example_results/report.md` or `summary.csv`.

Alternatively:

```bash
python -m goal_inventor run --cases all --out results
python -m goal_inventor datasets --cases all --rows 1000 --out datasets
python -m unittest discover -s tests -v
```

No installation is needed. Optional NumPy is used only for the separate
embedding-whitening workflow and its tests.

## What is actually in the attachment

| Cases | Attachment contents | Implementation treatment |
|---|---|---|
| 1–10 | Parameter tables and 11 sample rows per case, except the pump's 13 rows | Source tables and samples extracted exactly into `data/source_cases.json`; model equations, control roles and most goals are added assumptions |
| 11–19 | Domain, target name and key input names | Domain names follow the document; ranges, equations, goals and mechanisms are added assumptions |
| 20–30 | Missing from the supplied DOCX, despite its title | Eleven explicitly labeled supplemental demonstration cases |

The attachment has 112 sample rows across ten cases, not thirty supplied
1,000-row datasets. Newly generated data are labeled synthetic and do not
replace the original samples. The source manifest includes the original
filename, SHA-256, extracted paragraphs, parameter tables and sample rows.

Source audit findings are in `data/source_audit.json`. Some source sample values
also exceed their declared parameter ranges; the implementation retains the
original observations rather than silently changing them.

To restrict execution to the nineteen cases actually named in the attachment:

```bash
python -m goal_inventor run --cases document --out document_results
```

To extract another copy of the same source document:

```bash
python -m goal_inventor extract "Goal-Seeking Optimization - When Parameters Become Targets.docx" --out source_cases.json
```

Extraction preserves case definitions and observations. It does not infer
governing equations, causal actuator roles or new plant models from the text.
Adding a new domain requires a registered model function.

## How a candidate is invented

1. Represent a case by a target, actuator bounds, fixed context, a response
   model, and explicit modeled risk and resource constraints.
2. Optimize the existing system without structural changes.
3. Enumerate combinations of up to three of four domain-labeled mechanism
   primitives: capacity stage, stabilization buffer, recovery path and feedback.
   The default catalog therefore searches 15 architectures per case, including
   the baseline. Final combinations and settings are generated at runtime.
4. For each architecture, search bounded control settings using shared seeded
   random starts and coordinate refinement. The target is an output condition;
   the unknowns are the inputs and architecture.
5. Counter-abduce with context disturbances, actuator errors, output error and
   weaker-than-assumed mechanism effects. Search uses five scenarios. A separate
   held-out stress sample defaults to 24 scenarios.
6. Reject a candidate if **any** tested target, risk or cost constraint fails.
   Export the exact failing scenarios as counterexamples.
7. Compare the architecture to the declared prior catalog. By default that
   catalog contains the existing system and each individual primitive. A
   previously cataloged combination receives zero novelty.
8. Export settings, causal graph, same-controls primitive ablations, score
   components, provenance, tested output range and required validation experiment.

Control optimization and architectural invention are distinct: turning a known
actuator knob remains a known path; an uncataloged composition is a candidate
invention **relative to this local catalog**.

## Classification and scores

| Machine status | Meaning |
|---|---|
| `grounded_path_in_model` | A cataloged structure passes all tested synthetic scenarios |
| `invention_candidate_in_model` | An uncataloged combination passes all tested synthetic scenarios |
| `refuted_candidate_in_model` | The returned candidate settings fail one or more modeled checks |

“Refuted” refers to the particular candidate and settings. It is not a proof
that no feasible settings or design exists. Classification does not claim an
actual real-world hallucination has been detected.

The document's formula is retained:

```text
NS = (C + F + S) / 3 + N
```

Its numerical interpretation is deliberately explicit:

- `C`: 10 for a graph that satisfies this implementation's typed composition
  rules. This is a structural score, not an LLM judgment of prose coherence.
- `F`: 10 times the fraction of tested synthetic scenarios that pass.
- `S`: fixed at 1 out of 10 because there is no independently verified model
  or engineering evidence. Simulations are not counted as external support.
- `N`: 5 times the minimum Jaccard distance from a known architecture. This
  measures local structural difference, not patent novelty.

Hard constraint checks precede score ranking. A high NS cannot make a failed
candidate qualify. Positive-only local novelty is a subset of the document's
allowed range; negative novelty penalties are not implemented.

The best new candidate is selected by score, then modeled cost. It need not
outperform a feasible baseline on cost. Both the baseline and new candidates
are reported so this tradeoff is visible. The code does not claim a new design
was necessary merely because one can be constructed.

## Change the goal or search budget

```bash
python -m goal_inventor run --cases 1 --goal 95 --tolerance 1 --out pump
python -m goal_inventor run --cases 1,3,8 --trials 300 --refinement-rounds 10 --stress-scenarios 100 --out larger_search
python -m goal_inventor run --cases 1 --goal 10000 --out impossible_target
```

The last command deliberately requests an unreachable target under the pump
surrogate. It returns failed candidates and counterexamples, not a fabricated
success.

Default uncertainty assumptions are 4% relative context perturbations, 0.5%
of actuator range, 0.2% of output scale, and mechanism effect multipliers from
0.65 to 1. They are experimental settings, not measured uncertainty intervals.

```bash
python -m goal_inventor run --cases 1 --context-uncertainty 0.08 --actuator-uncertainty 0.01 --output-uncertainty 0.005 --effect-min 0.4 --out pump_stress
```

Held-out fractions describe a finite collection of synthetic tests. They are
not calibrated reliability probabilities or confidence intervals.

## Edit cases and prior knowledge

```bash
python -m goal_inventor catalog --out my_cases.json
python -m goal_inventor run --config my_cases.json --cases 1 --out modified_pump
```

The exported JSON contains controls, bounds, goals, tolerances, contexts,
mechanism assumptions and constraints. `data/cases.json` is a ready-made copy.
Changing input names requires changing the associated registered model.

For a different novelty baseline, create a JSON file such as:

```json
{
  "1": [[], ["m1"], ["m2"], ["m3"], ["m4"], ["m1", "m2"]]
}
```

```bash
python -m goal_inventor run --cases 1 --prior-catalog prior.json --out pump_with_prior
```

This marks `m1+m2` as known, preventing it from being called a new composition.
Mechanism ids are scoped to each case; `m1` means a different named mechanism
in different domains.

## Replace toy assumptions with evidence

`goal_inventor/models.py` defines thirty different process response functions.
They are simplified engineering-inspired equations, not calibrated simulators.
Every mechanism initially shares one of four **common, hand-assigned effect
profiles across all domains**. This deliberately makes the prototype easy to
run, but the resulting performance is not evidence about those technologies.

For new domains or measured effects:

1. Replace the relevant `base_response` branch with a calibrated simulator or
   externally validated prediction function, preserving its output interface.
2. Replace generic mechanism transformations in `response` with measured
   design changes and interactions. The current feedback primitive is a proxy
   for reduced risk/resource demand; it does not implement a live feedback law.
3. Add relevant physical balances, failure checks and equipment limits. The
   current risk and cost proxies do not cover all source parameters or process
   hazards, and their thresholds are not industrial standards.
4. Separate training, calibration and external evaluation sources. Do not
   treat the bundled generated CSVs as independent evidence for these models.
5. Expand the prior catalog from literature or prior-art evidence and retain
   the associated sources. This package performs no external novelty search.

The battery model assumes a fixed half-hour horizon and 100 Ah capacity;
nonnegative charging is optimized while discharge is held at zero. The solar
case treats dust removal as a maintenance decision. The reactor case is an
abstract dimensionless response, with no kinetics or real operating guidance.
Other domains also require additional plant-specific modeling before use.

The generated datasets use temporally correlated controls and exponential
output smoothing. They inject a generic risk multiplier in the middle 10% of
rows. These simplified dynamics are disclosed in dataset metadata and are not
the optimizer's static/fixed-horizon response model. The bundled source samples
are preserved separately and are not used to fit the toy equations.

## Concept whitening

The core engine uses explicit, named model concepts: process response, risk
load, resource demand and structural complexity. These are interpretable
features, **not learned neural Concept Whitening**.

An optional module implements ZCA whitening followed by orthogonal alignment
to supplied concept labels. It uses a training split and reports held-out
concept correlations. It takes numeric embeddings you already have; no neural
encoder is trained, and it does not affect the invention ranking.

```bash
python -m pip install numpy
python -m goal_inventor whiten --embeddings embeddings.npy --concepts concepts.npy --out whitening
```

Inputs must be aligned `[N,D]` embeddings and `[N,K]` concept labels with
`1 <= K <= D`. The training split must contain more than D rows, embeddings
must have full column rank and concepts must vary. Arrays are loaded with
pickle disabled. `AlignedWhitening.load()` reloads the saved transform.

## Files

| Path | Purpose |
|---|---|
| `goal_inventor/models.py` | Thirty model definitions and domain mechanism primitives |
| `goal_inventor/engine.py` | Architecture generation, optimization, counter-abduction, novelty and narratives |
| `goal_inventor/source.py` | DOCX extraction and source quality audit |
| `goal_inventor/io.py` | Configuration, synthetic datasets and result export |
| `goal_inventor/cw.py` | Optional concept-aligned whitening |
| `tests/` | Meaningful constraint, reproducibility, provenance and whitening tests |
| `data/source_cases.json` | Verbatim source extraction and document identity |
| `data/source_audit.json` | Sample counts, missing cases and source range violations |
| `data/cases.json` | Editable model configuration |
| `example_results/report.md` | Executed demonstration with all thirty cases |
| `example_results/results.json` | Full candidates, graphs, ablations and counterexamples |
| `example_results/summary.csv` | Compact comparison |
| `example_datasets/` | Thirty new, explicitly synthetic 1,000-row datasets |

For reproducibility, every result records the random seed, search budget,
uncertainty settings, prior catalog and model configuration. Do not use these
synthetic results as experimental findings in a paper without clearly labeling
their origin and replacing the unvalidated assumptions where required.
