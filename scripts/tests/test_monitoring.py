import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cli
from evaldesign.monitoring import backtest, backtest_suite, screen


class Monitoring(unittest.TestCase):
    def test_budget_and_unresolved(self):
        common = dict(published="2020-01-01", level="plausible", url="https://example.org")
        case = dict(
            event=dict(location="city", occurred="2021-01-01", reported="2021-01-02",
                       severity=1, credibility=1),
            sites=[dict(common, facility="plant", location="City")],
            links=[dict(common, source="plant", target="A", kind="oem", level="speculative"),
                   dict(common, source="plant", target="B", kind="oem", exposure_probability=0.5),
                   dict(common, source="B", target="plant", kind="supplier")],
            target_kind="oem",
            outcomes={"B": dict(affected=False, actionable=False)},
        )
        result = backtest(case, 1)
        self.assertEqual(result["alerts"], ["B"])
        self.assertEqual(result["false_alerts"], 1)
        self.assertEqual(result["brier"], 0.25)
        self.assertEqual(backtest(case)["unresolved"], 1)
        self.assertIsNone(result["recall_at_k"])

    def test_min_level_aliases_and_facility_in_path(self):
        common = dict(published="2020-01-01", url="https://example.org")
        event = dict(location="Oswego, NY", supplier="Novelis", occurred="2021-01-01",
                     reported="2021-01-02", severity=0.8, credibility=0.9)
        sites = [
            dict(common, facility="upstream", location="Saguenay, QC", supplier="Rio Tinto",
                 level="probable"),
            dict(common, facility="mill", location="Oswego, New York, USA",
                 location_aliases=["Oswego, NY"], supplier="Novelis Inc.",
                 supplier_aliases=["Novelis"], level="plausible"),
        ]
        links = [
            dict(common, source="upstream", target="mill", kind="supplier", level="probable"),
            dict(common, source="mill", target="Novelis Inc.", kind="supplier", level="plausible"),
            dict(common, source="Novelis Inc.", target="Ford", facility="mill",
                 kind="oem", level="plausible"),
            dict(common, source="Novelis Inc.", target="OtherOEM", facility="other-plant",
                 kind="oem", level="confirmed"),
        ]
        # Exact alias match works, partial substring does not.
        ranked = screen(event, sites, links)
        self.assertEqual([r["target"] for r in ranked if r["kind"] == "oem"], ["Ford"])
        self.assertEqual(screen(dict(event, location="Oswego"), sites, links), [])
        # min_level="confirmed" filters out plausible links.
        self.assertEqual(screen(event, sites, links, min_level="confirmed"), [])
        with self.assertRaises(ValueError):
            screen(event, sites, links, min_level="invalid")
        # Multi-tier upstream event traverses through "mill" and satisfies facility="mill" in path.
        upstream_event = dict(event, location="Saguenay, QC", supplier="Rio Tinto")
        up_ranked = screen(upstream_event, sites, links)
        self.assertEqual([r["target"] for r in up_ranked if r["kind"] == "oem"], ["Ford"])

    def test_backtest_suite_and_ablation(self):
        common = dict(published="2020-01-01", url="https://example.org")
        c1 = dict(
            case_id="inc-1",
            group_id="g1",
            event=dict(location="City A", supplier="Sup A", occurred="2021-01-01",
                       reported="2021-01-02", severity=1, credibility=1),
            sites=[dict(common, facility="p1", location="City A", supplier="Sup A", level="plausible")],
            links=[
                dict(common, source="p1", target="OEM1", kind="oem", level="plausible",
                     exposure_probability=0.8),
                dict(common, source="p1", target="OEM2", kind="oem", level="speculative",
                     exposure_probability=0.2),
            ],
            target_kind="oem",
            outcomes={
                "OEM1": dict(affected=True, disclosed="2021-01-12", actionable=True),
                "OEM2": dict(affected=False, actionable=False),
            },
        )
        c2 = dict(
            case_id="inc-2",
            group_id="g2",
            event=dict(location="City B", supplier="Sup B", occurred="2022-01-01",
                       reported="2022-01-02", severity=1, credibility=1),
            sites=[dict(common, facility="p2", location="City B", supplier="Sup B", level="confirmed")],
            links=[
                dict(common, source="p2", target="OEM3", kind="oem", level="confirmed",
                     exposure_probability=0.9),
            ],
            target_kind="oem",
            outcomes={"OEM3": dict(affected=True, disclosed="2022-01-22", actionable=True)},
        )
        single = backtest_suite([c1], k=2)
        self.assertFalse(single["promotion_eligible"])
        self.assertIsNone(single["ablation_vs_confirmed_only"]["paired_bootstrap"])

        report = backtest_suite([c1, c2], k=2)
        self.assertEqual(report["n_incidents"], 2)
        self.assertEqual(report["n_groups"], 2)
        self.assertTrue(report["promotion_eligible"])
        self.assertEqual(report["recall_at_k"], 1.0)
        self.assertEqual(report["location_only_recall_at_k"], 1.0)
        self.assertEqual(report["total_false_alerts"], 1)
        self.assertEqual(report["lead_days"]["mean"], 15.0)
        ablation = report["ablation_vs_confirmed_only"]
        self.assertEqual(ablation["confirmed_only_recall_at_k"], 0.5)
        self.assertEqual(ablation["recall_delta"], 0.5)
        self.assertEqual(ablation["recovered_incidents"], ["inc-1"])
        self.assertIsNotNone(ablation["paired_bootstrap"])

        # CLI --suite and --min-level work cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            path.write_text(json.dumps({"cases": [c1, c2]}), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli.main(["backtest", "--suite", str(path), "--k", "2"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(buf.getvalue())["recall_at_k"], 1.0)
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli.main(["backtest", "--suite", str(path), "--k", "2", "--min-level", "confirmed"])
            self.assertEqual(code, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["recall_at_k"], 0.5)
            self.assertNotIn("ablation_vs_confirmed_only", parsed)


class RankingTest(unittest.TestCase):
    def test_grouped_search(self):
        from tempfile import TemporaryDirectory
        from evaldesign.ranking import experiment

        common = dict(published="2020-01-01", level="confirmed", url="https://example.org")
        cases = []
        for n, split in enumerate(["dev", "selection", "selection", "test", "test"]):
            cases.append(dict(case_id=str(n), group_id=str(n), split=split,
                              event=dict(location="city", occurred="2021-01-01", reported="2021-01-02",
                                         severity=1, credibility=1),
                              sites=[dict(common, facility="plant", location="City")],
                              links=[dict(common, source="plant", target="Z", kind="oem"),
                                     dict(common, source="plant", target="B", kind="supplier"),
                                     dict(common, source="B", target="A", kind="oem")],
                              target_kind="oem", outcomes={"A": dict(affected=True, disclosed="2021-01-05"),
                                                          "Z": dict(affected=False)}))
        with TemporaryDirectory() as folder:
            history = Path(folder) / "search.jsonl"
            result = experiment({"cases": cases}, 1, history, final=True)
            self.assertTrue(result["promoted"])
            cases[-1]["group_id"] = "0"
            with self.assertRaisesRegex(ValueError, "leaks"):
                experiment({"cases": cases}, 1, history)
