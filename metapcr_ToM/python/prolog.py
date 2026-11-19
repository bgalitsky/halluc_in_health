"""Thin bridge from Python to the SWI-Prolog verifier (batch mode)."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PL = ROOT / "prolog"


def run_queries(facts: list[str], queries: list[tuple[str, str]], timeout=3600) -> dict[str, str]:
    """facts: Prolog clauses (strings ending in '.'); queries: (id, goal_term).
    Returns id -> summary atom printed by prolog/runner.pl."""
    with tempfile.TemporaryDirectory() as td:
        cf = Path(td) / "cases.pl"
        qf = Path(td) / "queries.pl"
        cf.write_text(":- style_check(-discontiguous).\n" + "\n".join(facts) + "\n")
        qf.write_text("\n".join(f"q('{i}', {g})." for i, g in queries) + "\n")
        cmd = ["swipl", "--stack_limit=4g", "-q", str(PL / "metapcr.pl"), str(PL / "runner.pl"),
               str(cf), str(qf)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-3000:])
        out = {}
        for line in p.stdout.splitlines():
            if "\t" in line:
                k, v = line.split("\t", 1)
                out[k] = v
        missing = [i for i, _ in queries if i not in out]
        if missing:
            raise RuntimeError(f"{len(missing)} queries produced no output, e.g. {missing[:3]}\n"
                               + p.stderr[-2000:])
        return out


def run_goal(files: list[Path], goal: str, timeout=600, quiet=True) -> subprocess.CompletedProcess:
    cmd = ["swipl", *(["-q"] if quiet else []), "-g", goal, "-t", "halt", *map(str, files)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
