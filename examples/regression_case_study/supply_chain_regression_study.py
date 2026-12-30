"""Self-contained supply-chain regression-catching and guided-improvement case study.

Uses only Python stdlib and evaldesign (no external repository required):
  A. Evidence audit regression catch (evaldesign.evidence.audit): catches illustrative,
     unverified, and contradictory citations before any answer-level metric is trusted.
  B. Confirmed-only ablation (evaldesign.monitoring.backtest_suite, k=2): shows retaining
     probable/plausible/speculative leads improves Recall@2 across 18 independent incidents.
  C. Grouped ranking regression & guided improvement (evaldesign.ranking.experiment, k=1):
     shows heavy hop decay (0.5) regresses sharply vs default (0.1), while removing arbitrary
     hop decay (0.0) is selected on selection and promoted on the one-time blind test.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
sys.dont_write_bytecode = True

from evaldesign import evidence, monitoring, ranking  # noqa: E402
from evaldesign.hillclimb import paired_bootstrap  # noqa: E402


def _evidence_regression_part() -> dict:
    base_docs = [
        {"task_id": "t1", "source_id": "s1"},
        {"task_id": "t2", "source_id": "s2"},
        {"task_id": "t3", "source_id": "s3"},
    ]
    clean_run = {
        "tasks": {"t1": "Verify tier-1 link", "t2": "Verify facility site", "t3": "Verify downstream OEM"},
        "documents": base_docs,
        "claims": [
            {
                "claim_id": "c1", "inferred": False, "valid_at": "2024-06",
                "evidence": [{"source_id": "s1", "url": "https://example.org/s1", "excerpt": "Plant A supplies OEM X.",
                              "verified": True, "illustrative": False, "stance": "supports",
                              "publisher": "Pub 1", "published": "2024-06-01"}],
            },
            {
                "claim_id": "c2", "inferred": False, "valid_at": "2024-07",
                "evidence": [{"source_id": "s2", "url": "https://example.org/s2", "excerpt": "Supplier B operates Plant A.",
                              "verified": True, "illustrative": False, "stance": "supports",
                              "publisher": "Pub 2", "published": "2024-07-01"}],
            },
            {
                "claim_id": "c3", "inferred": False, "valid_at": "2024-08",
                "evidence": [{"source_id": "s3", "url": "https://example.org/s3", "excerpt": "OEM X sources Sheet Y from Plant A.",
                              "verified": True, "illustrative": False, "stance": "supports",
                              "publisher": "Pub 3", "published": "2024-08-01"}],
            },
        ],
    }
    regressed_run = {
        "tasks": clean_run["tasks"],
        "documents": base_docs,
        "claims": [
            {
                "claim_id": "c1", "inferred": False, "valid_at": "2024-06",
                "evidence": [{"source_id": "s1", "url": "https://example.org/s1", "excerpt": "Illustrative link.",
                              "verified": True, "illustrative": True, "stance": "supports",
                              "publisher": "Pub 1", "published": "2024-06-01"}],
            },
            {
                "claim_id": "c2", "inferred": False, "valid_at": "2024-07",
                "evidence": [{"source_id": "s2", "url": "https://example.org/s2", "excerpt": "Unverified excerpt.",
                              "verified": False, "illustrative": False, "stance": "supports",
                              "publisher": "Pub 2", "published": "2024-07-01"}],
            },
            {
                "claim_id": "c3", "inferred": False, "valid_at": "2024-08",
                "evidence": [
                    {"source_id": "s3", "url": "https://example.org/s3", "excerpt": "OEM X sources Sheet Y.",
                     "verified": True, "illustrative": False, "stance": "supports",
                     "publisher": "Pub 3", "published": "2024-08-01"},
                    {"source_id": "s4", "url": "https://example.org/s4", "excerpt": "OEM X denied sourcing from Plant A.",
                     "verified": True, "illustrative": False, "stance": "contradicts",
                     "publisher": "Pub 4", "published": "2024-08-05"},
                ],
            },
        ],
    }
    clean = evidence.audit(clean_run)
    regressed = evidence.audit(regressed_run)
    return {
        "clean_backed": clean["backed"],
        "clean_asserted": clean["asserted"],
        "clean_backed_rate": clean["evidence_backed_rate"],
        "regressed_backed": regressed["backed"],
        "regressed_asserted": regressed["asserted"],
        "regressed_backed_rate": regressed["evidence_backed_rate"],
        "backed_rate_delta": regressed["evidence_backed_rate"] - clean["evidence_backed_rate"],
        "flagged_claims": [
            {"claim_id": c["claim_id"], "backed": c["backed"], "review": c["review"]}
            for c in regressed["claims"]
        ],
    }


def _make_incident(idx: int, split: str, topology: str) -> dict:
    common = {"published": "2023-01-01", "url": f"https://example.org/inc-{idx:02d}"}
    site_level = "confirmed" if "confirmed" in topology else "probable"
    event = {
        "occurred": "2024-01-10",
        "reported": "2024-01-12",
        "location": f"City-{idx:02d}",
        "supplier": f"Sup-{idx:02d}",
        "severity": 0.9,
        "credibility": 0.9,
    }
    sites = [{**common, "facility": f"plant-{idx:02d}", "location": f"City-{idx:02d}",
              "supplier": f"Sup-{idx:02d}", "level": site_level}]
    if topology == "2hop_confirmed_vs_1hop_probable":
        links = [
            {**common, "source": f"plant-{idx:02d}", "target": "DecoyOEM", "kind": "oem", "level": "probable", "exposure_probability": 0.25},
            {**common, "source": f"plant-{idx:02d}", "target": "Tier1", "kind": "supplier", "level": "confirmed"},
            {**common, "source": "Tier1", "target": "AffectedOEM", "kind": "oem", "level": "confirmed", "exposure_probability": 0.85},
        ]
    elif topology == "2hop_probable_vs_1hop_plausible":
        links = [
            {**common, "source": f"plant-{idx:02d}", "target": "DecoyOEM", "kind": "oem", "level": "plausible", "exposure_probability": 0.25},
            {**common, "source": f"plant-{idx:02d}", "target": "Tier1", "kind": "supplier", "level": "probable"},
            {**common, "source": "Tier1", "target": "AffectedOEM", "kind": "oem", "level": "probable", "exposure_probability": 0.80},
        ]
    elif topology == "3hop_confirmed_vs_1hop_probable":
        links = [
            {**common, "source": f"plant-{idx:02d}", "target": "DecoyOEM", "kind": "oem", "level": "probable", "exposure_probability": 0.25},
            {**common, "source": f"plant-{idx:02d}", "target": "Tier2", "kind": "supplier", "level": "confirmed"},
            {**common, "source": "Tier2", "target": "Tier1", "kind": "supplier", "level": "confirmed"},
            {**common, "source": "Tier1", "target": "AffectedOEM", "kind": "oem", "level": "confirmed", "exposure_probability": 0.85},
        ]
    elif topology == "3hop_probable_vs_1hop_plausible":
        links = [
            {**common, "source": f"plant-{idx:02d}", "target": "DecoyOEM", "kind": "oem", "level": "plausible", "exposure_probability": 0.25},
            {**common, "source": f"plant-{idx:02d}", "target": "Tier2", "kind": "supplier", "level": "probable"},
            {**common, "source": "Tier2", "target": "Tier1", "kind": "supplier", "level": "probable"},
            {**common, "source": "Tier1", "target": "AffectedOEM", "kind": "oem", "level": "probable", "exposure_probability": 0.80},
        ]
    else:
        raise ValueError(f"unknown topology: {topology}")
    return {
        "case_id": f"inc-{idx:02d}",
        "group_id": f"grp-{idx:02d}",
        "split": split,
        "topology": topology,
        "event": event,
        "sites": sites,
        "links": links,
        "target_kind": "oem",
        "outcomes": {
            "AffectedOEM": {"affected": True, "disclosed": "2024-01-30", "actionable": True},
            "DecoyOEM": {"affected": False, "actionable": False},
        },
    }


def _build_suite() -> dict:
    topologies = [
        "2hop_confirmed_vs_1hop_probable",
        "2hop_probable_vs_1hop_plausible",
        "3hop_confirmed_vs_1hop_probable",
        "3hop_confirmed_vs_1hop_probable",
        "3hop_probable_vs_1hop_plausible",
        "3hop_probable_vs_1hop_plausible",
    ]
    cases = []
    idx = 1
    for split in ("dev", "selection", "test"):
        for topology in topologies:
            cases.append(_make_incident(idx, split, topology))
            idx += 1
    return {"dataset": "synthetic-multi-tier-regression-suite", "cases": cases}


def _compare_hop_penalty(cases: list[dict], baseline_p: float, candidate_p: float, k: int = 1) -> dict:
    base_rows = {}
    cand_rows = {}
    for c in cases:
        rb = monitoring.backtest(c, k=k, hop_penalty=baseline_p)
        rc = monitoring.backtest(c, k=k, hop_penalty=candidate_p)
        base_rows[c["case_id"]] = {"group_id": c["group_id"], "outcome": rb["recall_at_k"], "false_alerts": rb["false_alerts"]}
        cand_rows[c["case_id"]] = {"group_id": c["group_id"], "outcome": rc["recall_at_k"], "false_alerts": rc["false_alerts"]}
    boot = paired_bootstrap(base_rows, cand_rows, confidence=0.95, n_bootstrap=2000, seed=0)
    return {
        "baseline_hop_penalty": baseline_p,
        "candidate_hop_penalty": candidate_p,
        "baseline_recall_at_k": sum(r["outcome"] for r in base_rows.values()) / len(base_rows),
        "candidate_recall_at_k": sum(r["outcome"] for r in cand_rows.values()) / len(cand_rows),
        "baseline_false_alerts": sum(r["false_alerts"] for r in base_rows.values()),
        "candidate_false_alerts": sum(r["false_alerts"] for r in cand_rows.values()),
        "paired_bootstrap": boot,
    }


def run_study(out_dir: str | Path | None = None) -> dict:
    evidence_part = _evidence_regression_part()
    suite = _build_suite()
    cases = suite["cases"]

    ablation = monitoring.backtest_suite(cases, k=2)
    test_cases = [c for c in cases if c["split"] == "test"]
    regression_vs_default = _compare_hop_penalty(test_cases, baseline_p=0.1, candidate_p=0.5, k=1)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(out_dir) if out_dir is not None else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        history = work / "ranking_search.jsonl"
        for marker in (history, history.with_suffix(history.suffix + ".blind-test")):
            if marker.exists():
                marker.unlink()
        search = ranking.experiment(suite, k=1, history=history, final=True)

    return {
        "case_study": "supply-chain-disruption-monitor",
        "synthetic": True,
        "n_incidents": len(cases),
        "splits": {s: sum(1 for c in cases if c["split"] == s) for s in ("dev", "selection", "test")},
        "evidence_regression": evidence_part,
        "confirmed_only_ablation_k2": {
            "n_incidents": ablation["n_incidents"],
            "n_groups": ablation["n_groups"],
            "promotion_eligible": ablation["promotion_eligible"],
            "recall_at_2": ablation["recall_at_k"],
            "confirmed_only_recall_at_2": ablation["ablation_vs_confirmed_only"]["confirmed_only_recall_at_k"],
            "recall_delta": ablation["ablation_vs_confirmed_only"]["recall_delta"],
            "paired_bootstrap": ablation["ablation_vs_confirmed_only"]["paired_bootstrap"],
        },
        "ranking_regression_catch_test_k1": regression_vs_default,
        "ranking_search_k1": {
            "k": search["k"],
            "development": search["development"],
            "selected": search["selected"],
            "selection_gain": search["selection_gain"],
            "promoted": search["promoted"],
            "blind": search["blind"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the self-contained supply-chain regression case study.")
    parser.add_argument("--out", help="Optional JSON output file path")
    args = parser.parse_args()
    text = json.dumps(run_study(), indent=2, ensure_ascii=False) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
