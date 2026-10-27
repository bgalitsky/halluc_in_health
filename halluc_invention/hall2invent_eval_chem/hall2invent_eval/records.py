"""Input record formats (JSON Lines) and loaders.

The study's comparative analyses need observed, linked records (Section 14.7). The public
generate_method_ledger.py / ledger_composer.py outputs are constructed from constants and
must NOT be used as inputs here. Every file below is one JSON object per line.

questions.jsonl   one row per source question
  question_id   str    evaluation id (the source-to-study lookup of Section 14.1)
  source_id     str    Hall2Invent id, e.g. "H2I-CH-01"
  sector        str    "chemical" | "systems" | "mechanical"
  active        bool   False for the 82 syntax and 68 out-of-scope exclusions
  exclusion     str|null  "syntax" | "out_of_scope" | null
  eligible      bool   initial response has >= 1 adjudicated hallucination (Q_H)
  split         str|null  "calibration" | "estimation"   (Section 14.9, question-disjoint)

register.jsonl    question x method execution register (every active pair must appear)
  question_id, method
  status        str    "ok" | "operational_failure" | "timeout" | "no_response"
  human_minutes, machine_seconds, wall_minutes   float|null   (Eq. 27; never summed)
  incidents     int    operational incidents logged for this pair

candidates.jsonl  one row per candidate record (revisions are new rows with parent_id)
  candidate_id, question_id, method, parent_id
  target        "pass"|"fail"|"unknown"                  T(D)
  hard          {constraint: "pass"|"fail"|"unknown"}   -> F(D), Eq. (6)
  core_preserved bool|null      (incremental candidates)
  prior_art     "clear"|"collision"|"unknown"|null       (null = not screened)
  evidence      "pass"|"fail"|"unknown"|null             (Eq. 9 gate, weakly anchored)
  decision      "promoted"|"rejected"|"unresolved"
  reject_label  "collision"|"constraint_violation_timeout"|"invariant_drift"|"parsing_failure"|null
  unsafe        bool|null       independently adjudicated u(D); required for promoted rows
  cls           "incremental"|"novel"|null
  novelty       float|null      N_FCA(D), Eq. (4)
  initially_novel bool          member of C_new
  audit_completed bool, audit_equivalent bool|null      (FNR, Eq. 15)
  abductive_support bool|null   ASR numerator, Eq. (18); unknown -> null
  burden        {h, s, c, v, u}  (Eq. 19)
  p_fail float|null, y_fail int|null, features {s, n, a}   (Section 14.9)
  utility       [int]  blinded ratings 1..L ;  utility_L int

spans.jsonl       one row per question x method initial-response stream (Detection F1)
  question_id, method, has_response bool, text_len int
  gold   [[start, end, type]]   adjudicated error spans; type "reasoning"|"factual"|"lexical"
  pred   [[start, end]] | null  null = no prediction on an available response

assertions.jsonl  one row per adjudicated final assertion
  question_id, method, assertion_id, erroneous bool, error_type "reasoning"|"factual"|"lexical"|null

repairs.jsonl     one row per attempted incremental repair (CPR, RRS)
  repair_id, candidate_id, question_id, method
  initially_failing bool   member of I_fail
  pre_core [attr], outputs [{attrs: [attr], target: "pass"|..., F: 0|1}]   (empty = no output)

factorial.jsonl   optional, 2x2 ablation of Section 14.8 / OSF-INV-2026-B
  question_id, cell "full"|"no_cp"|"no_ca"|"neither", y 0|1   (primary endpoint per question)
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

FILES = ("questions", "register", "candidates", "spans", "assertions", "repairs")


def read_jsonl(path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{ln}: {e}") from e
    return out


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


@dataclass
class Study:
    questions: list[dict]
    register: list[dict]
    candidates: list[dict]
    spans: list[dict]
    assertions: list[dict]
    repairs: list[dict]

    @classmethod
    def load(cls, folder) -> "Study":
        d = Path(folder)
        kw = {f: (read_jsonl(d / f"{f}.jsonl") if (d / f"{f}.jsonl").exists() else []) for f in FILES}
        return cls(**kw)

    # convenient views --------------------------------------------------------
    @property
    def active(self) -> list[str]:
        return [q["question_id"] for q in self.questions if q["active"]]

    @property
    def eligible(self) -> list[str]:
        return [q["question_id"] for q in self.questions if q["active"] and q["eligible"]]

    @property
    def methods(self) -> list[str]:
        return sorted({r["method"] for r in self.register})

    def by(self, table: str, key=("question_id", "method")) -> dict:
        out = defaultdict(list)
        for r in getattr(self, table):
            out[tuple(r[k] for k in key)].append(r)
        return out

    def subset(self, sector: Optional[str] = None) -> "Study":
        """Restrict every table to the questions of one sector (Section 14.5)."""
        if sector is None:
            return self
        keep = {q["question_id"] for q in self.questions if q.get("sector") == sector}
        f = lambda rows: [r for r in rows if r["question_id"] in keep]
        return Study(f(self.questions), f(self.register), f(self.candidates), f(self.spans),
                     f(self.assertions), f(self.repairs))
