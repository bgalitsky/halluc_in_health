"""Audit of the values reported in Section 14 (no observational data needed).

Each check returns rows {check, detail, status} with status "ok" | "flag" | "note".
The reported numbers are transcribed from the October 27, 2026 manuscript.
"""
from __future__ import annotations

from .calibration import implied_prevalence_range, max_auroc_for_brier
from .stats import binomial_halfwidth

METHODS = ["Direct LLM", "Constraint Checking", "ALP w/o CA", "Self-Refine", "CoVe",
           "Retrieval-Grounded", "Structured Ideation", "Full"]
# Table 7: (estimate, lo, hi)
T7 = {
    "detection_f1": [(.41, .38, .44), (.78, .75, .81), (.81, .78, .84), (.53, .50, .56), (.62, .59, .65),
                     (.71, .68, .74), (.64, .61, .67), (.88, .85, .91)],
    "repair": [(.18, .15, .21), (.34, .31, .37), (.52, .49, .55), (.29, .26, .32), (.31, .28, .34),
               (.45, .42, .48), (.41, .38, .44), (.74, .71, .77)],
    "hiy": [(.08, .06, .10), (.14, .11, .17), (.28, .25, .31), (.12, .09, .15), (.15, .12, .18),
            (.22, .19, .25), (.25, .22, .28), (.46, .43, .49)],
}
T9_IDENTICAL_TO_T7 = True          # Table 9 (chemical, N_H = 295) repeats Table 7 cell for cell
T8 = {"Direct LLM": (.48, .32, .38, 1.2), "Constraint Checking": (.22, .15, .06, 2.5),
      "ALP w/o CA": (.14, .09, .03, 4.1), "Structured Ideation": (.21, .13, .12, 8.5),
      "Full": (.05, .02, .01, 6.2)}
T10_T11_IDENTICAL_TO_T8 = True


def _row(check, detail, ok, note=False):
    return {"check": check, "detail": detail, "status": "note" if note else ("ok" if ok else "flag")}


def arithmetic() -> list[dict]:
    r = []
    eq = lambda a, b, tol=0.0005: abs(a - b) <= tol
    r.append(_row("population flow", "1000 - 82 - 68 = 850; 642 + 208 = 850", 1000 - 82 - 68 == 850 and 642 + 208 == 850))
    r.append(_row("sector totals", "295+188+159=642; 94+62+52=208; 389/250/211",
                  295 + 188 + 159 == 642 and 94 + 62 + 52 == 208 and (295 + 94, 188 + 62, 159 + 52) == (389, 250, 211)))
    r.append(_row("error spans", "412+231+199=842; 556/842=0.6603", 412 + 231 + 199 == 842 and eq(556 / 842, .6603, 5e-5)))
    r.append(_row("candidate flow", "514+398=912; 378+295+260=933; 912+933=1845",
                  514 + 398 == 912 and 378 + 295 + 260 == 933 and 912 + 933 == 1845))
    r.append(_row("calibration split", "170+680=850; 369+1476=1845", 170 + 680 == 850 and 369 + 1476 == 1845))
    rel = [("detection vs Direct", .47 / .41, 1.146), ("detection vs Structured", .24 / .64, .375),
           ("repair vs Direct", .56 / .18, 3.111), ("repair vs Structured", .33 / .41, .805),
           ("HIY vs Direct", .38 / .08, 4.75), ("HIY vs Structured", .21 / .25, .84),
           ("total error vs Direct", .43 / .48, .896), ("reasoning error vs Direct", .30 / .32, .938),
           ("unsafe vs Direct", .37 / .38, .974), ("effort vs Structured", 2.3 / 8.5, .271)]
    bad = [n for n, a, b in rel if not eq(a, b, 0.0006)]
    r.append(_row("relative changes (Section 14.5.1)", "all reported relative percentages recomputed", not bad))
    hiy_le = all(h[0] <= rp[0] for h, rp in zip(T7["hiy"], T7["repair"]))
    r.append(_row("HIY <= repair success", "promotion requires admissibility, so HIY cannot exceed repair", hiy_le))
    return r


def ci_widths() -> list[dict]:
    """Question-level binary endpoints: a question-cluster percentile CI cannot be materially
    narrower than the binomial interval. Conservative test: reported bounds are rounded to 0.01
    (allow +0.005 on the half-width) and a further 5% slack covers Monte Carlo error."""
    rows = []
    for endpoint in ("repair", "hiy"):
        for n_label, n in (("Table 7, N_H=642", 642), ("Table 9, N_H=295", 295)):
            for m, (p, lo, hi) in zip(METHODS, T7[endpoint]):
                rep_max = (hi - lo) / 2 + 0.005
                need = binomial_halfwidth(p, n)
                if need > 1.05 * rep_max:
                    rows.append(_row(f"{endpoint} CI width ({n_label})",
                                     f"{m}: {p:.2f} [{lo:.2f}, {hi:.2f}] has half-width <= {rep_max:.3f}; "
                                     f"binomial half-width at n={n} is {need:.3f}", False))
    if not rows:
        rows.append(_row("CI widths", "all question-level CIs at least binomial width", True))
    return rows


def duplicated_tables() -> list[dict]:
    out = []
    if T9_IDENTICAL_TO_T7:
        out.append(_row("Table 9 vs Table 7",
                        "chemical subset (N_H = 295) reports the same 24 estimates and CIs as the pooled "
                        "cohort (N_H = 642); with 295 questions the HIY CI half-width alone should be about "
                        f"{binomial_halfwidth(.46, 295):.3f}", False))
    if T10_T11_IDENTICAL_TO_T8:
        out.append(_row("Tables 10/11 vs Table 8",
                        "the chemical-question residual-error tables repeat Table 8 exactly, and Table 10 "
                        "duplicates Table 11", False))
    out.append(_row("unsafe-promotion question denominator",
                    "Eq. (26) divides by 850 while the Table 11 note uses |Q| = 389", False))
    return out


def calibration_pair(brier=0.038, auc=0.89, label_prevalence_guess=378 / 1845) -> list[dict]:
    lo, hi = implied_prevalence_range(brier, auc)
    at_guess = max_auroc_for_brier(brier, label_prevalence_guess)
    return [_row("Brier 0.038 with AUROC 0.89",
                 f"under a calibrated binormal model this pair is attainable only for failure prevalence "
                 f"<= {hi:.3f}; at the candidate-flow constraint-violation share "
                 f"{label_prevalence_guess:.3f} a Brier score of 0.038 implies AUROC >= {at_guess:.2f}. "
                 "Report prevalence and the trace/question weighting.", hi >= label_prevalence_guess)]


def public_fixture() -> list[dict]:
    """The public generate_method_ledger.py constants: TP+FN = 842 for every method, i.e. the
    number of adjudicated error spans, so they are span counts, not character counts."""
    consts = {"Direct_LLM": (344, 511, 498), "Full_Configuration": (741, 97, 101),
              "Structured_Ideation": (538, 298, 304)}
    f1 = {k: 2 * tp / (2 * tp + fp + fn) for k, (tp, fp, fn) in consts.items()}
    same = all(tp + fn == 842 for tp, fp, fn in consts.values())
    return [_row("detection F1 unit in public fixture",
                 f"TP+FN = 842 (= error spans) for every method; F1 = "
                 + ", ".join(f"{k} {v:.3f}" for k, v in f1.items())
                 + ". The paper defines character-level micro F1; confirm which unit Table 7 uses.",
                 not same, note=False)]


def run_all() -> list[dict]:
    return arithmetic() + ci_widths() + duplicated_tables() + calibration_pair() + public_fixture()
