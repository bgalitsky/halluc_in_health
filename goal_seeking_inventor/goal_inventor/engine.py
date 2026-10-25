"""Abduction by structural composition; counter-abduction by bounded stress tests."""
from dataclasses import dataclass, asdict, replace
from itertools import combinations
import math
import random

from .models import response


@dataclass(frozen=True)
class SearchConfig:
    seed: int = 42
    random_trials: int = 70
    refinement_rounds: int = 6
    max_mechanisms: int = 3
    heldout_scenarios: int = 24
    context_uncertainty: float = 0.04
    actuator_uncertainty: float = 0.005
    output_uncertainty: float = 0.002
    effect_min: float = 0.65

    def validate(self):
        if self.random_trials < 1 or self.refinement_rounds < 0:
            raise ValueError("Trials must be positive and refinement rounds nonnegative")
        if not 1<=self.max_mechanisms<=4 or self.heldout_scenarios<1:
            raise ValueError("max_mechanisms must be 1..4; heldout_scenarios must be positive")
        if not 0<=self.context_uncertainty<=0.5 or not 0<=self.actuator_uncertainty<=0.5:
            raise ValueError("Uncertainties must be between 0 and 0.5")
        if not 0<=self.output_uncertainty<=0.5 or not 0<=self.effect_min<=1:
            raise ValueError("Invalid output uncertainty or mechanism effectiveness")


def goal_gap(case, output):
    if case.mode == "at_least":
        raw = case.goal-case.tolerance-output
    elif case.mode == "at_most":
        raw = output-case.goal-case.tolerance
    else:
        raw = abs(output-case.goal)-case.tolerance
    return max(0.0,raw)/case.scale


def evaluate(case, vector, architecture, scenario):
    settings = [max(0,min(1,x+e)) for x,e in zip(vector,scenario["actuator_error"])]
    value = response(case,settings,architecture,scenario["context"],scenario["effect_factor"])
    value["output"] += scenario["output_bias"]*case.scale
    violations = {"target":goal_gap(case,value["output"]),
                  "risk":max(0,value["risk"]-case.risk_limit),
                  "cost":max(0,value["cost"]-case.cost_limit)}
    value.update({"violations":violations,"passed":max(violations.values())<=1e-10,
                  "scenario_id":scenario["id"]})
    return value


def scenarios(case, config, heldout=False):
    """Training corners plus a separate reproducible random stress sample.

    Empirical pass fractions are descriptive: no independence, real-world
    reliability, or exhaustive interval proof is claimed.
    """
    nominal = {"id":"nominal","context":dict(case.context),
               "actuator_error":[0.0]*len(case.controls),"effect_factor":1.0,"output_bias":0.0}
    result = [] if heldout else [nominal]
    rng = random.Random(config.seed+case.id*7919+(999983 if heldout else 0))
    count = config.heldout_scenarios if heldout else 4
    for i in range(count):
        sign = (-1 if i%2==0 else 1)
        context = {}
        for k,value in case.context.items():
            factor = rng.uniform(-1,1) if heldout else (sign if i<2 else sign*(-1)**len(context))
            # Relative perturbations preserve positive small quantities such as
            # fouling=0.0002; a unit floor would corrupt their physical scale.
            magnitude = abs(value) if value else 1.0
            context[k] = value+factor*config.context_uncertainty*magnitude
        error = [config.actuator_uncertainty*(rng.uniform(-1,1) if heldout else (sign if i<2 else -sign))
                 for _ in case.controls]
        result.append({"id":f"{'heldout' if heldout else 'search'}_{i+1}",
                       "context":context,"actuator_error":error,
                       "effect_factor":rng.uniform(config.effect_min,1) if heldout else config.effect_min,
                       "output_bias":config.output_uncertainty*(rng.uniform(-1,1) if heldout else -sign)})
    return result


def objective(case, vector, architecture, training):
    values = [evaluate(case,vector,architecture,s) for s in training]
    violation = max(sum(v["violations"].values()) for v in values)
    distance = sum(abs(x-b) for x,b in zip(vector,case.initial_vector()))/len(vector)
    nominal = values[0]
    # Lexicographic-like penalty: a successful model constraint check is still
    # performed separately; the objective alone never authorizes classification.
    target_error = abs(nominal["output"]-case.goal)/case.scale
    centering_weight = 1.0 if case.mode=="setpoint" else 0.01
    return 10000*violation+0.03*max(v["cost"] for v in values)+0.02*distance+centering_weight*target_error


def optimize(case, architecture, config, training):
    """Seeded global sampling followed by bounded coordinate pattern search.

    Failure means no solution was found under this finite search budget.
    It does not establish that a feasible design is mathematically impossible.
    """
    # Common random numbers give each structure the same starting vectors.
    rng = random.Random(config.seed+case.id*104729)
    n = len(case.controls)
    starts = [case.initial_vector(),(0.5,)*n,(0.0,)*n,(1.0,)*n]
    starts += [tuple(rng.random() for _ in range(n)) for _ in range(config.random_trials)]
    ranked = sorted((objective(case,v,architecture,training),v) for v in starts)
    best_score,best = ranked[0]
    for _,initial in ranked[:3]:
        v = initial
        score = objective(case,v,architecture,training)
        for round_id in range(config.refinement_rounds):
            step = 0.18*(0.55**round_id)
            for dimension in range(n):
                for sign in (-1,1):
                    trial = list(v)
                    trial[dimension] = min(1,max(0,trial[dimension]+sign*step))
                    trial = tuple(trial)
                    trial_score = objective(case,trial,architecture,training)
                    if trial_score<score:
                        score,v = trial_score,trial
        if score<best_score:
            best_score,best = score,v
    return best,best_score


def architectures(case, maximum):
    yield ()
    keys = tuple(m.key for m in case.mechanisms)
    for count in range(1,maximum+1):
        yield from combinations(keys,count)


def relative_novelty(architecture, known):
    a = set(architecture)
    if tuple(sorted(a)) in known:
        return 0.0
    distances = [1-len(a & set(k))/max(1,len(a | set(k))) for k in known]
    return 5*min(distances)


def make_narrative(case, architecture, settings, nominal, ablations):
    mechanisms = {m.key:m for m in case.mechanisms}
    steps = [{"id":"goal","kind":"goal", "text":
              f"Seek {case.target_name} {case.mode} {case.goal:g} {case.unit}; tolerance {case.tolerance:g}."}]
    steps.append({"id":"controls","kind":"intervention", "text":
                  "Set "+", ".join(f"{k}={v:.5g}" for k,v in settings.items())+"."})
    for key in architecture:
        m = mechanisms[key]
        steps.append({"id":key,"kind":"structural_change","text":m.name+": "+m.explanation,
                      "assumed_effects":asdict(m),"ablation":ablations[key]})
    steps.append({"id":"prediction","kind":"model_prediction","text":
                  f"The nominal synthetic model predicts {nominal['output']:.5g} {case.unit}.",
                  "evidence":"uncalibrated surrogate computation"})
    steps.append({"id":"experiment","kind":"required_validation","text":
                  "Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances."})
    edges = [{"from":"goal","to":"controls","relation":"motivates"}]
    for key in architecture:
        edges.append({"from":"controls","to":key,"relation":"combined_with"})
        edges.append({"from":key,"to":"prediction","relation":"assumed_causal_effect"})
    if not architecture:
        edges.append({"from":"controls","to":"prediction","relation":"evaluated_by_model"})
    edges.append({"from":"prediction","to":"experiment","relation":"requires_test"})
    return {"nodes":steps,"edges":edges}


def solve_case(case, config=None, known_architectures=None):
    config = config or SearchConfig()
    config.validate()
    known = {(),*((m.key,) for m in case.mechanisms)}
    if known_architectures is not None:
        valid_keys = {m.key for m in case.mechanisms}
        known = set()
        for architecture in known_architectures:
            if len(set(architecture))!=len(architecture) or not set(architecture)<=valid_keys:
                raise ValueError("Invalid known architecture")
            known.add(tuple(sorted(architecture)))
        if not known:
            raise ValueError("At least one prior architecture is required for relative novelty")
    train = scenarios(case,config)
    heldout = scenarios(case,config,heldout=True)
    candidates = []
    for architecture in architectures(case,config.max_mechanisms):
        vector,score = optimize(case,architecture,config,train)
        nominal = evaluate(case,vector,architecture,train[0])
        search_values = [evaluate(case,vector,architecture,s) for s in train]
        heldout_values = [evaluate(case,vector,architecture,s) for s in heldout]
        all_values = search_values+heldout_values
        passed = all(v["passed"] for v in all_values)
        known_structure = tuple(sorted(architecture)) in known
        status = ("grounded_path_in_model" if known_structure else "invention_candidate_in_model") if passed else "refuted_candidate_in_model"
        counterexamples = []
        for scenario,value in zip(train+heldout,all_values):
            if not value["passed"]:
                counterexamples.append({"scenario":scenario,"prediction":value})
        novelty = relative_novelty(architecture,known)
        # Synthetic evidence is not independent support: cap S at 1/10.
        C,F,S,N = 10.0,10*sum(v["passed"] for v in all_values)/len(all_values),1.0,novelty
        ns = (C+F+S)/3+N
        ablations = {}
        for key in architecture:
            reduced = tuple(k for k in architecture if k!=key)
            prediction = response(case,vector,reduced)
            ablations[key] = {"without_output":prediction["output"],
                              "output_difference":nominal["output"]-prediction["output"],
                              "risk_difference":nominal["risk"]-prediction["risk"],
                              "cost_difference":nominal["cost"]-prediction["cost"],
                              "controls_reoptimized":False}
        candidates.append({"architecture":list(architecture),
                           "mechanisms":[asdict(m) for m in case.mechanisms if m.key in architecture],
                           "settings":case.settings(vector),"normalized_settings":list(vector),
                           "status":status,"passes_tested_scenarios":passed,
                           "known_structure":known_structure,"nominal":nominal,
                           "search_objective":score,
                           "heldout_pass_fraction":sum(v["passed"] for v in heldout_values)/len(heldout_values),
                           "tested_scenarios":len(all_values),
                           "worst_output_min":min(v["output"] for v in all_values),
                           "worst_output_max":max(v["output"] for v in all_values),
                           "maximum_risk":max(v["risk"] for v in all_values),
                           "maximum_cost":max(v["cost"] for v in all_values),
                           "counterexamples":counterexamples,
                           "narrative_score":{"C":C,"F":F,"S":S,"N":N,"NS":ns,
                            "rationale":{"C":"Valid typed graph under declared composition rules, not a language coherence judgment.",
                                         "F":"10 times pass fraction across the enumerated synthetic scenarios.",
                                         "S":"Fixed at 1: no independently validated performance evidence.",
                                         "N":"5 times minimum Jaccard distance from the declared prior architecture catalog."}},
                           "narrative":make_narrative(case,architecture,case.settings(vector),nominal,ablations)})
    # Hard validity is ranked first. Narrative score cannot rescue a violation.
    candidates.sort(key=lambda x:(not x["passes_tested_scenarios"],
                                   -x["narrative_score"]["NS"] if x["passes_tested_scenarios"] else x["search_objective"],
                                   x["maximum_cost"],len(x["architecture"])))
    inventions = [x for x in candidates if x["status"]=="invention_candidate_in_model"]
    baseline = next(x for x in candidates if not x["architecture"])
    return {"case":case.to_dict(),"search_config":asdict(config),
            "known_architectures":[list(x) for x in sorted(known)],
            "baseline":baseline,"best":candidates[0],
            "best_invention":inventions[0] if inventions else None,
            "feasible_invention_count":len(inventions),
            "architectures_searched":len(candidates),"candidates":candidates,
            "evidence_level":"uncalibrated_synthetic_model_only",
            "limitation":"Finite search and finite stress tests; no feasibility proof, empirical verification, or external novelty search."}
