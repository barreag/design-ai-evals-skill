"""Tests verifying the published cross-agent regression case studies stay accurate."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASES_DIR = ROOT / "examples" / "regression_case_study"
sys.dont_write_bytecode = True


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, CASES_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RegressionCaseStudies(unittest.TestCase):
    def test_fundep_case_study_matches_artifact(self):
        mod = _load("fundep_regression_study", "fundep_regression_study.py")
        result = mod.run_study()
        checked_in = json.loads((CASES_DIR / "fundep_results.json").read_text(encoding="utf-8"))
        self.assertEqual(result, checked_in)
        self.assertTrue(result["spec_valid"])
        self.assertEqual(result["diagnosis"]["cause"], "structure")
        by_id = {r["candidate_id"]: r for r in result["search"]}
        self.assertEqual(by_id["c1"]["status"], "early_stopped")
        self.assertEqual(by_id["c2"]["status"], "rejected")
        self.assertEqual(
            by_id["c2"]["guardrail_violations"][0]["guardrail_id"],
            "escaped_ineligible_approval",
        )
        self.assertEqual(by_id["c3"]["status"], "accepted")
        self.assertTrue(result["blind_test"]["comparison"]["accepted"])
        self.assertGreater(result["blind_test"]["comparison"]["ci"][0], 0)
        self.assertEqual(result["blind_test"]["final"]["guardrails"]["escaped_ineligible_approval"], 0.0)
        self.assertEqual(result["hitl"]["report_metrics"]["escaped_error_rate"], 0.0)

    def test_supply_chain_case_study_matches_artifact(self):
        mod = _load("supply_chain_regression_study", "supply_chain_regression_study.py")
        result = mod.run_study()
        checked_in = json.loads((CASES_DIR / "supply_chain_results.json").read_text(encoding="utf-8"))
        self.assertEqual(result, checked_in)
        self.assertEqual(result["evidence_regression"]["backed_rate_delta"], -1.0)
        self.assertTrue(result["confirmed_only_ablation_k2"]["promotion_eligible"])
        self.assertGreater(result["confirmed_only_ablation_k2"]["paired_bootstrap"]["ci"][0], 0)
        self.assertLess(result["ranking_regression_catch_test_k1"]["paired_bootstrap"]["delta"], 0)
        self.assertTrue(result["ranking_search_k1"]["promoted"])
        self.assertGreater(result["ranking_search_k1"]["blind"]["comparison"]["ci"][0], 0)


if __name__ == "__main__":
    unittest.main()
