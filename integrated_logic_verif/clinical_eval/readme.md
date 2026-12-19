Accompanying code and verification scripts for **"Validating Clinical Reasoning of LLMs Across Domains with Labeled Logic Programs"** (release tag `v2.1.0-clin`).

---

## Repository Layout

```text
.
├── README.md
├── round2.py                                  # Aggregate consistency, Wilson CI, & exact test checks
├── rst_clin_weights_v2.json                   # Fitted RST discourse coefficients (train N = 1,940)
├── sample_episodes.jsonl                      # Sample clinical oncology test fixtures
├── integrated_logic_verif/
│   └── llp_labeled_lp.pl                      # SWI-Prolog multi-profile Labeled Logic Program engine
└── clinical_eval/
    ├── run_oncology_pipeline.py               # End-to-end clinical verification & cost accounting
    └── mixed_effects_rd.R                     # Mixed-effects logistic regression & parametric bootstrap
```

---

## Requirements

* **Python 3.10+** (standard library only; no third-party packages required)
* **SWI-Prolog 9.2.0+** (`swipl` available on `PATH`)
* **R 4.2+** with `lme4` (`install.packages("lme4")`)

---

## 1. Aggregate Table Verification (`round2.py`)

Reproduces exact counts, 95% Wilson score confidence intervals, reader-level sign-flip $p$-values, McNemar exact tests, and margin checks across **Tables 5, 5a, 7a, 8a, 9c, and 9d**:

```bash
python3 round2.py
```

---

## 2. Clinical Oncology Verification Pipeline

### Run Standalone Prolog Demo
Verify that the multi-profile LLP interpreter (`temp`, `arg`, `prob`, `hybrid`) executes properly:

```bash
swipl -q -s integrated_logic_verif/llp_labeled_lp.pl -g "demo, halt."
```

### Run Clinical Pipeline on Sample Episodes
Executes claim extraction accounting, RST discourse weighting with the $\lambda = 0.45$ clinical salience floor, SWI-Prolog hybrid verification, and stage-level latency/cost logging:

```bash
python3 clinical_eval/run_oncology_pipeline.py \
  --input sample_episodes.jsonl \
  --output out_traces.jsonl \
  --weights rst_clin_weights_v2.json \
  --prolog-engine integrated_logic_verif/llp_labeled_lp.pl
```

To evaluate the paired ablation without the clinical salience floor (Table 10a):

```bash
python3 clinical_eval/run_oncology_pipeline.py \
  --input sample_episodes.jsonl \
  --output out_traces_no_floor.jsonl \
  --weights rst_clin_weights_v2.json \
  --prolog-engine integrated_logic_verif/llp_labeled_lp.pl \
  --disable-salience-floor
```

---

## 3. Clinical Reader Study Statistical Analysis (Table 9b)

Estimates standardized risk differences for unsafe acceptance across the $N = 154$ adjudicated incorrect recommendations using mixed-effects logistic regression (`accepted ~ condition + generator + (1 | reader_id)`), 10,000 parametric bootstrap simulations, and Holm-adjusted two-sided likelihood-ratio tests:

```bash
Rscript clinical_eval/mixed_effects_rd.R
```

*(Optional)* Pass a path to case-level reader review records (with columns `reader_id`, `condition`, `generator`, `is_incorrect`, `accepted`):

```bash
Rscript clinical_eval/mixed_effects_rd.R path/to/reader_reviews.csv
```

---

## Data Availability Note

* **Autoimmune narrative corpus:** Available in the project repository (`prolog/data/diseases_with_patient_complaints1000.xlsx`).
* **Moscow Oncology Colloquium records:** De-identified clinical episodes are restricted under institutional ethics and patient confidentiality agreements; `sample_episodes.jsonl` provides synthetic structural fixtures matching the evaluation schema.
