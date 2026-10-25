from dataclasses import replace
from itertools import combinations
from pathlib import Path
import json
import math
import tempfile
import unittest

from goal_inventor.engine import (SearchConfig, architectures, evaluate, goal_gap,
                                  relative_novelty, scenarios, solve_case)
from goal_inventor.io import dump_json, generate_dataset, load_cases, select_cases
from goal_inventor.models import catalog, response


class ModelTests(unittest.TestCase):
    def test_thirty_registered_models_and_provenance(self):
        cases = load_cases()
        self.assertEqual([c.id for c in cases],list(range(1,31)))
        self.assertEqual(len(select_cases(cases,"document")),19)
        self.assertEqual(len(select_cases(cases,"20-30")),11)
        for case in cases:
            self.assertEqual(case.provenance,"supplemental_not_in_document" if case.id>19 else "document_detailed" if case.id<=10 else "document_summary")
            for vector in ((0.0,)*len(case.controls),(1.0,)*len(case.controls),case.initial_vector()):
                result = response(case,vector)
                self.assertTrue(all(math.isfinite(result[k]) for k in ("output","risk","cost")))

    def test_control_bounds_and_invalid_mechanisms_are_rejected(self):
        case = catalog()[0]
        for vector in ((-0.1,0.5),(float("nan"),0.5),(1.01,0.5),(0.5,)):
            with self.assertRaises(ValueError):
                response(case,vector)
        for arch in (("m1","m1"),("imaginary",)):
            with self.assertRaises(ValueError):
                response(case,(0.5,0.5),arch)

    def test_hard_target_directions(self):
        case = catalog()[0]
        self.assertEqual(goal_gap(case,100),0)
        self.assertGreater(goal_gap(case,80),0)
        low = catalog()[7]
        self.assertEqual(goal_gap(low,0.1),0)
        self.assertGreater(goal_gap(low,1),0)
        point = catalog()[6]
        self.assertEqual(goal_gap(point,22),0)
        self.assertGreater(goal_gap(point,25),0)

    def test_architectures_are_generated_and_relative_novelty_respects_prior(self):
        case = catalog()[0]
        generated = list(architectures(case,3))
        self.assertEqual(len(generated),15)
        prior = {(),*((m.key,) for m in case.mechanisms)}
        self.assertEqual(relative_novelty(("m1",),prior),0)
        self.assertGreater(relative_novelty(("m1","m2"),prior),0)
        prior.add(("m1","m2"))
        self.assertEqual(relative_novelty(("m1","m2"),prior),0)

    def test_white_box_search_does_not_call_failed_candidate_invention(self):
        impossible = replace(catalog()[0],goal=10000)
        config = SearchConfig(random_trials=3,refinement_rounds=1,heldout_scenarios=3)
        result = solve_case(impossible,config)
        self.assertIsNone(result["best_invention"])
        self.assertEqual(result["feasible_invention_count"],0)
        self.assertTrue(all(c["status"]=="refuted_candidate_in_model" for c in result["candidates"]))
        self.assertTrue(all(c["counterexamples"] for c in result["candidates"]))

    def test_feasible_baseline_and_compositions_are_classified_separately(self):
        case = replace(catalog()[0],goal=50,cost_limit=10,risk_limit=10)
        config = SearchConfig(random_trials=3,refinement_rounds=1,heldout_scenarios=3,
                              context_uncertainty=0,actuator_uncertainty=0,output_uncertainty=0)
        result = solve_case(case,config)
        self.assertEqual(result["baseline"]["status"],"grounded_path_in_model")
        self.assertIsNotNone(result["best_invention"])
        self.assertGreater(len(result["best_invention"]["architecture"]),1)
        for candidate in result["candidates"]:
            if candidate["status"]=="invention_candidate_in_model":
                self.assertTrue(candidate["passes_tested_scenarios"])
                self.assertGreater(candidate["narrative_score"]["N"],0)

    def test_reproducible_search_and_disjoint_scenarios(self):
        case = catalog()[0]
        config = SearchConfig(random_trials=3,refinement_rounds=1,heldout_scenarios=3)
        self.assertEqual(solve_case(case,config),solve_case(case,config))
        training = {s["id"] for s in scenarios(case,config)}
        heldout = {s["id"] for s in scenarios(case,config,heldout=True)}
        self.assertFalse(training & heldout)

    def test_counter_abduction_exposes_risk_violation(self):
        case = catalog()[0]
        scenario = scenarios(case,SearchConfig())[0]
        scenario["context"]["suction_pressure"] = 85
        result = evaluate(case,(1,1),(),scenario)
        self.assertFalse(result["passed"])
        self.assertGreater(result["violations"]["risk"],0)

    def test_small_context_quantities_keep_their_scale(self):
        case = catalog()[1]
        for scenario in scenarios(case,SearchConfig())+scenarios(case,SearchConfig(),heldout=True):
            self.assertGreaterEqual(scenario["context"]["fouling"],0.00019)
            self.assertLessEqual(scenario["context"]["fouling"],0.00021)

    def test_config_roundtrip_and_negative_tolerance(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"catalog.json"
            dump_json(path,[c.to_dict() for c in catalog()])
            self.assertEqual(load_cases(path),catalog())
            data = json.loads(path.read_text())
            data[0]["tolerance"] = -1
            dump_json(path,data)
            with self.assertRaises(ValueError):
                load_cases(path)

    def test_time_series_schema_and_count(self):
        import csv
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"data.csv"
            generate_dataset(catalog()[0],path,rows=100)
            with path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),100)
            self.assertTrue(all(row["synthetic"]=="1" for row in rows))
            self.assertEqual(sum(int(row["fault_indicator"]) for row in rows),10)
            self.assertIn("flow",rows[0])
            self.assertIn("instantaneous_model_output",rows[0])


if __name__=="__main__":
    unittest.main()
