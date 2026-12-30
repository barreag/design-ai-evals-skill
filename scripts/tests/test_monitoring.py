import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaldesign.monitoring import backtest


class Monitoring(unittest.TestCase):
    def test_budget_and_unresolved(self):
        common = dict(published="2020-01-01", level="plausible", url="https://example.org")
        case = dict(event=dict(location="city", occurred="2021-01-01", reported="2021-01-02",
                               severity=1, credibility=1),
                    sites=[dict(common, facility="plant", location="City")],
                    links=[dict(common, source="plant", target="A", kind="oem", level="speculative"),
                           dict(common, source="plant", target="B", kind="oem", exposure_probability=0.5),
                           dict(common, source="B", target="plant", kind="supplier")],
                    target_kind="oem", outcomes={"B": dict(affected=False, actionable=False)})
        result = backtest(case, 1)
        self.assertEqual(result["alerts"], ["B"])
        self.assertEqual(result["false_alerts"], 1)
        self.assertEqual(result["brier"], 0.25)
        self.assertEqual(backtest(case)["unresolved"], 1)
        self.assertIsNone(result["recall_at_k"])
