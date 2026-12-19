#!/usr/bin/env bash
# run_all_checks.sh
# Executes all ValidLLP4LLM verification scripts, Prolog checks, and R analyses
# sequentially with strict exit-code enforcement.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

echo "============================================================"
echo "ValidLLP4LLM Verification Suite (v2.1.0-clin)"
echo "============================================================"

# 1. Verify required tools and repository files
echo "[1/5] Checking dependencies and required files..."
for cmd in python3 swipl Rscript; do
    if ! command -v "${cmd}" >/dev/null 2>&1; then
        echo "ERROR: Required executable '${cmd}' not found on PATH." >&2
        exit 1
    fi
done

for file in \
    "round2.py" \
    "rst_clin_weights_v2.json" \
    "sample_episodes.jsonl" \
    "integrated_logic_verif/llp_labeled_lp.pl" \
    "clinical_eval/run_oncology_pipeline.py" \
    "clinical_eval/mixed_effects_rd.R"; do
    if [[ ! -f "${file}" ]]; then
        echo "ERROR: Required file '${file}' is missing." >&2
        exit 1
    fi
done
echo "      All executables and files verified."

# 2. Aggregate table counts, Wilson intervals, and exact tests
echo "[2/5] Running round2.py aggregate checks..."
python3 round2.py

# 3. Standalone SWI-Prolog multi-profile LLP interpreter demo
echo "[3/5] Running SWI-Prolog LLP interpreter demo..."
swipl -q -s integrated_logic_verif/llp_labeled_lp.pl -g "demo, halt."

# 4. Clinical oncology verification pipeline (with and without salience floor)
echo "[4/5] Running clinical oncology pipeline on sample_episodes.jsonl..."
mkdir -p out_checks
python3 clinical_eval/run_oncology_pipeline.py \
    --input sample_episodes.jsonl \
    --output out_checks/out_traces.jsonl \
    --weights rst_clin_weights_v2.json \
    --prolog-engine integrated_logic_verif/llp_labeled_lp.pl

python3 clinical_eval/run_oncology_pipeline.py \
    --input sample_episodes.jsonl \
    --output out_checks/out_traces_no_floor.jsonl \
    --weights rst_clin_weights_v2.json \
    --prolog-engine integrated_logic_verif/llp_labeled_lp.pl \
    --disable-salience-floor

# Assert non-empty output traces matching input line count
IN_LINES=$(wc -l < sample_episodes.jsonl)
OUT_LINES=$(wc -l < out_checks/out_traces.jsonl)
if [[ "${IN_LINES}" -ne "${OUT_LINES}" ]]; then
    echo "ERROR: Trace count mismatch (${OUT_LINES} output vs ${IN_LINES} input)." >&2
    exit 1
fi
echo "      Verified ${OUT_LINES}/${IN_LINES} episode traces written to out_checks/."

# 5. Clinical reader study mixed-effects logistic regression & bootstrap (Table 9b)
echo "[5/5] Running R mixed-effects analysis (Table 9b)..."
Rscript clinical_eval/mixed_effects_rd.R

echo "============================================================"
echo "SUCCESS: All verification stages completed with exit code 0."
echo "============================================================"
