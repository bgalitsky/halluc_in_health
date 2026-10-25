"""Configuration, synthetic observations, and human-readable result export."""
from dataclasses import replace
import csv
import json
import math
from pathlib import Path
import random

from .models import Case, Control, Mechanism, catalog, response


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def validate_case(case):
    if not 1<=case.id<=30 or case.mode not in {"at_least","at_most","setpoint"}:
        raise ValueError("Case id must have a registered model (1..30); invalid goal mode")
    if not case.controls or len({c.name for c in case.controls})!=len(case.controls):
        raise ValueError("Controls must be nonempty and unique")
    for c in case.controls:
        if not all(math.isfinite(x) for x in (c.low,c.high,c.initial)) or not c.low<c.high or not c.low<=c.initial<=c.high:
            raise ValueError(f"Invalid control bounds: {c.name}")
    for value in [case.goal,case.tolerance,case.scale,case.risk_limit,case.cost_limit,*case.context.values()]:
        if not math.isfinite(value):
            raise ValueError("Case values must be finite")
    if case.scale<=0 or case.tolerance<0 or case.risk_limit<=0 or case.cost_limit<=0:
        raise ValueError("Invalid scale, tolerance or constraints")
    if len({m.key for m in case.mechanisms})!=len(case.mechanisms):
        raise ValueError("Duplicate mechanism key")
    for m in case.mechanisms:
        if m.key in {"goal","controls","prediction","experiment"}:
            raise ValueError("Mechanism key conflicts with a reserved graph node id")
        if not all(math.isfinite(v) for v in (m.gain,m.risk_reduction,m.energy_saving,m.cost)):
            raise ValueError("Mechanism coefficients must be finite")
        if not 0<=m.gain<=1 or not 0<=m.risk_reduction<=1 or not 0<=m.energy_saving<=1 or m.cost<0:
            raise ValueError("Invalid mechanism coefficients")
    # Keep registered model input names. New models require Python registration.
    original = next(c for c in catalog() if c.id==case.id)
    if {c.name for c in case.controls}!={c.name for c in original.controls} or set(case.context)!=set(original.context):
        raise ValueError("Changing input names requires updating the registered Python model")
    # Exercise the model to reject singular or physically invalid input domains.
    for v in (case.initial_vector(),(0.0,)*len(case.controls),(1.0,)*len(case.controls)):
        try:
            values = response(case,v)
        except (ValueError,ZeroDivisionError,OverflowError,TypeError) as exc:
            raise ValueError("Invalid domain for registered model") from exc
        if not all(math.isfinite(values[k]) for k in ("output","risk","cost")):
            raise ValueError("Model returned nonfinite values")


def load_cases(path=None):
    if path is None:
        cases = catalog()
    else:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        cases = [Case(**{**c,"controls":tuple(Control(**x) for x in c["controls"]),
                          "mechanisms":tuple(Mechanism(**x) for x in c["mechanisms"])}) for c in raw]
    if len({c.id for c in cases})!=len(cases):
        raise ValueError("Duplicate case ids")
    for c in cases:
        validate_case(c)
    return cases


def generate_dataset(case, path, rows=1000, seed=42):
    """Correlated control time series with explicit synthetic lag/fault states.

    Target response is exponentially smoothed for illustration. Optimizer uses
    the static/horizon surrogate, not this lag model. These rows are NOT source
    observations, training data, or independent validation evidence.
    """
    if rows<1:
        raise ValueError("rows must be positive")
    rng = random.Random(seed+case.id*997)
    vector = list(case.initial_vector())
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fields = ["timestamp",*[c.name for c in case.controls],*case.context,
              case.target_name,"instantaneous_model_output","risk_proxy","resource_proxy",
              "target_value","system_state","fault_indicator","synthetic","fault_multiplier"]
    # Some context parameters share the output's name only in user modifications.
    if len(set(fields))!=len(fields):
        raise ValueError("Dataset column names collide")
    smoothed = response(case,vector)["output"]
    with path.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for t in range(rows):
            vector = [min(1,max(0,0.93*x+0.07*rng.random()+rng.gauss(0,0.025))) for x in vector]
            context = {k:v+0.015*(abs(v) if v else 1)*math.sin(t/80+index) for index,(k,v) in enumerate(case.context.items())}
            value = response(case,vector,context=context)
            fault = rows//2<=t<rows//2+max(1,rows//10)
            # Inject a declared generic risk fault, rather than relabeling a
            # monotone ramp as a fault or claiming a domain-specific diagnosis.
            multiplier = 1.8 if fault else 1.0
            risk = value["risk"]*multiplier
            smoothed = 0.8*smoothed+0.2*value["output"]
            state = "Fault" if risk>1 else "Warning" if risk>0.8 else "Normal"
            writer.writerow({"timestamp":t,**case.settings(vector),**context,
                             case.target_name:smoothed,"instantaneous_model_output":value["output"],
                             "risk_proxy":risk,"resource_proxy":value["resource"],
                             "target_value":case.goal,"system_state":state,
                             "fault_indicator":int(fault),"synthetic":1,"fault_multiplier":multiplier})


def write_results(results, out, manifest=None):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    dump_json(out/"results.json",{"schema_version":1,"source_manifest":manifest,
              "scope":"Uncalibrated synthetic demonstration; finite search and stress tests only.",
              "cases":results})
    with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        fields = ["case_id","title","provenance","status","goal","tolerance","unit",
                  "nominal_output","worst_output_min","worst_output_max","maximum_risk",
                  "maximum_cost","architecture","narrative_score","heldout_pass_fraction",
                  "baseline_passed","invention_count"]
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for result in results:
            c,b = result["case"],result["best"]
            writer.writerow({"case_id":c["id"],"title":c["title"],"provenance":c["provenance"],
                "status":b["status"],"goal":c["goal"],"tolerance":c["tolerance"],"unit":c["unit"],
                "nominal_output":b["nominal"]["output"],"worst_output_min":b["worst_output_min"],
                "worst_output_max":b["worst_output_max"],"maximum_risk":b["maximum_risk"],
                "maximum_cost":b["maximum_cost"],"architecture":"+".join(b["architecture"]) or "baseline",
                "narrative_score":b["narrative_score"]["NS"],"heldout_pass_fraction":b["heldout_pass_fraction"],
                "baseline_passed":result["baseline"]["passes_tested_scenarios"],
                "invention_count":result["feasible_invention_count"]})
    lines = ["# Goal seeking invention experiment", "",
       "These are generated design hypotheses tested in uncalibrated synthetic models. "
       "The report establishes neither real-world feasibility nor patent novelty. "
       "A failed search does not establish infeasibility. Numeric scores are transparent heuristics.", ""]
    if manifest:
        lines.extend([f"The source contains {manifest['document_case_count']} cases. Missing ids: "
                      +", ".join(map(str,manifest["missing_case_ids"]))+". Supplemental cases are labeled below.",""])
    lines.extend(["| Case | Scope | Best status | Goal | Predicted | Tested range | New feasible combinations |",
                  "|---|---|---|---:|---:|---|---:|"])
    for result in results:
        c,b = result["case"],result["best"]
        lines.append(f"| {c['id']} {c['title']} | {c['provenance']} | {b['status']} | {c['goal']:g} | {b['nominal']['output']:.4g} | [{b['worst_output_min']:.4g}, {b['worst_output_max']:.4g}] | {result['feasible_invention_count']} |")
    for result in results:
        c,b = result["case"],result["best"]
        lines.extend(["",f"## Case {c['id']} {c['title']}","",
            f"Source: `{c['provenance']}`. Goal: {c['target_name']} {c['mode']} {c['goal']:g} {c['unit']}, tolerance {c['tolerance']:g}.","",
            f"Status: **{b['status']}**. {result['architectures_searched']} structures searched. "
            f"{b['tested_scenarios']} nominal and stress scenarios tested per candidate. "
            f"Held-out pass fraction: {b['heldout_pass_fraction']:.3f}.","",
            f"Optimized baseline passes all tested scenarios: {result['baseline']['passes_tested_scenarios']}. "
            "Baseline failure means this finite search did not find a qualifying solution.",""])
        for node in b["narrative"]["nodes"]:
            lines.extend([f"- {node['text']}"])
        lines.extend(["",f"Maximum modeled risk: {b['maximum_risk']:.4g} / {c['risk_limit']:g}. "
            f"Maximum resource plus capital cost: {b['maximum_cost']:.4g} / {c['cost_limit']:g}.","",
            "Narrative scores: "+", ".join(f"{k}={b['narrative_score'][k]:.3f}" for k in ("C","F","S","N","NS"))+".","",
            "S=1 because model computations provide no independently verified evidence. "
            "Novelty is structural distance from the declared catalog (baseline and individual primitives by default).",""])
        if b["counterexamples"]:
            counter = b["counterexamples"][0]
            lines.extend(["First counterexample: `"+json.dumps(counter,ensure_ascii=False)+"`",""])
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def select_cases(cases, selection):
    if selection=="all":
        return cases
    if selection=="document":
        return [c for c in cases if c.provenance.startswith("document_")]
    selected = set()
    try:
        for part in selection.split(","):
            if "-" in part:
                a,b = map(int,part.split("-"))
                if a>b:
                    raise ValueError()
                selected.update(range(a,b+1))
            else:
                selected.add(int(part))
    except ValueError as exc:
        raise ValueError("Use all, document, an id, a range, or comma-separated ids") from exc
    if not selected or selected-{c.id for c in cases}:
        raise ValueError("Case selection contains missing ids")
    return [c for c in cases if c.id in selected]
