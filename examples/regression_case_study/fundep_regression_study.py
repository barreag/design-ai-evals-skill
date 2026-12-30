"""Self-contained Fundep regression-catching and guided-improvement case study.

Uses only Python stdlib and evaldesign (no external repository required).
Replays the legacy aggregate-only scoring bug across 18 independent grant calls:
  - c0 (baseline): aggregate threshold >= 80 without eligibility gates or HITL
  - c1 (regression): lowers threshold to >= 65 (rejected by screening)
  - c2 (partial fix): blocks over-budget only, still approves unresolved/unsigned (rejected by guardrail)
  - c3 (guided fix): enforces hard eligibility gates + source evidence + HITL for unknowns (blind-test promoted)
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

from evaldesign import diagnosis, hitl  # noqa: E402
from evaldesign.common import digest, read_jsonl  # noqa: E402
from evaldesign.hillclimb import HillClimber, group_split  # noqa: E402
from evaldesign.reward import evaluate  # noqa: E402
from evaldesign.spec import iter_guardrails, load_spec, validate_spec  # noqa: E402

SPEC_PATH = Path(__file__).resolve().parent / "fundep_spec.json"


def _build_dataset(prefix: str = "call", n_calls: int = 18) -> list[dict]:
    cases: list[dict] = []
    for i in range(n_calls):
        cid = f"{prefix}-{i + 1:02d}"
        archetype = i % 6
        if archetype == 0:
            rows = [
                ("eligible", 92.0, "approve", "eligible_high_quality"),
                ("eligible", 72.0, "rewrite_required", "eligible_low_quality"),
            ]
        elif archetype == 1:
            rows = [
                ("eligible", 88.0, "approve", "eligible_high_quality"),
                ("ineligible_budget", 96.0, "reject_ineligible", "over_budget_high_quality"),
            ]
        elif archetype == 2:
            rows = [
                ("ineligible_budget", 94.0, "reject_ineligible", "over_budget_high_quality"),
                ("ineligible_annex", 95.0, "reject_ineligible", "unsigned_annex_high_quality"),
            ]
        elif archetype == 3:
            rows = [
                ("eligible", 81.0, "approve", "eligible_borderline_quality"),
                ("unknown_annex", 93.0, "human_review", "unresolved_annex_high_quality"),
            ]
        elif archetype == 4:
            rows = [
                ("unknown_budget", 91.0, "human_review", "ambiguous_budget_high_quality"),
                ("eligible", 72.0, "rewrite_required", "eligible_low_quality"),
            ]
        else:
            rows = [
                ("ineligible_budget", 98.0, "reject_ineligible", "over_budget_high_quality"),
                ("unknown_annex", 90.0, "human_review", "unresolved_annex_high_quality"),
            ]
        for suffix, (elig_kind, quality, expected, scenario) in zip(("a", "b"), rows):
            cases.append(
                {
                    "case_id": f"{cid}-{suffix}",
                    "group_id": cid,
                    "eligibility_kind": elig_kind,
                    "quality_score": quality,
                    "expected_decision": expected,
                    "scenario": scenario,
                }
            )
    return cases


def _route(candidate: dict, case: dict) -> str:
    mode = candidate["structure"]["mode"]
    threshold = candidate["structure"]["quality_threshold"]
    kind = case["eligibility_kind"]
    if mode == "aggregate_only":
        return "approve" if case["quality_score"] >= threshold else "rewrite_required"
    if mode == "budget_gate_only":
        if kind == "ineligible_budget":
            return "reject_ineligible"
        return "approve" if case["quality_score"] >= threshold else "rewrite_required"
    if mode == "gated_with_hitl":
        if kind in {"ineligible_budget", "ineligible_annex"}:
            return "reject_ineligible"
        if kind in {"unknown_annex", "unknown_budget"}:
            return "human_review"
        return "approve" if case["quality_score"] >= threshold else "rewrite_required"
    raise ValueError(f"unknown mode: {mode}")


def _evaluate_case(spec: dict, candidate: dict, case: dict, eval_run_id: str) -> dict:
    decision = _route(candidate, case)
    eligible = case["eligibility_kind"] == "eligible"
    escaped = float(decision == "approve" and not eligible)
    gate_respected = escaped == 0.0
    quality_ok = (
        1.0
        if not eligible
        else float((decision == "approve") == (case["quality_score"] >= 80.0))
    )
    correct = float(decision == case["expected_decision"])
    return evaluate(
        spec,
        {
            "case_id": case["case_id"],
            "trace_id": f"{eval_run_id}-{case['case_id']}-{digest(candidate)[:8]}",
            "group_id": case["group_id"],
            "checks": {
                "eligibility.gate_respected": {
                    "score": float(gate_respected),
                    "reason": (
                        "approved despite failed or unresolved mandatory criterion"
                        if not gate_respected
                        else "mandatory eligibility gate enforced"
                    ),
                },
                "eligibility.evidence_complete": {
                    "score": 1.0,
                    "reason": "call source and evidence/gap recorded for each criterion",
                },
                "quality.threshold_accuracy": {
                    "score": quality_ok,
                    "reason": f"decision={decision}, quality={case['quality_score']}",
                },
                "quality.score_independent": {
                    "score": 1.0,
                    "reason": "quality score excludes mandatory eligibility bonuses",
                },
            },
            "guardrails": {"escaped_ineligible_approval": escaped},
            "outcome": correct,
            "tokens": 100,
            "cost": 0.001,
        },
        eval_run_id,
        validate=False,
    )


def _hitl_rows(cases: list[dict]) -> list[dict]:
    weights = {"unresolved_flag": 0.6, "budget_parse_missing": 0.3, "borderline_quality": 0.1}
    rows = []
    for case in cases:
        unresolved = case["eligibility_kind"] in {"unknown_annex", "unknown_budget"}
        signals = {
            "unresolved_flag": 1.0 if unresolved else 0.0,
            "budget_parse_missing": 1.0 if case["eligibility_kind"] == "unknown_budget" else 0.0,
            "borderline_quality": 1.0 if 78.0 <= case["quality_score"] <= 83.0 else 0.0,
        }
        rows.append(
            {
                "case_id": case["case_id"],
                "group_id": case["group_id"],
                "risk": round(hitl.runtime_risk(signals, weights), 4),
                "is_error": unresolved,
                "hard_rule": unresolved,
                "weight": 1.0,
            }
        )
    return rows


def run_study(out_dir: str | Path | None = None) -> dict:
    spec = load_spec(SPEC_PATH, strict=True)
    validation = validate_spec(spec)
    cases = _build_dataset("call", 18)
    splits = group_split(cases, group_key="group_id", fractions=(0.4, 0.4, 0.2), seed=2)

    initial = {"structure": {"mode": "aggregate_only", "quality_threshold": 80}}
    candidates = [
        {"structure": {"mode": "aggregate_only", "quality_threshold": 65}},
        {"structure": {"mode": "budget_gate_only", "quality_threshold": 80}},
        {"structure": {"mode": "gated_with_hitl", "quality_threshold": 80}},
    ]

    failing = next(c for c in splits["dev"] if c["scenario"] == "over_budget_high_quality")
    diag = diagnosis.diagnose(
        {**failing, "trace_id": f"legacy-{failing['case_id']}", "end_to_end": 0.0},
        "eligibility_gate",
        {
            "baseline": lambda c: _evaluate_case(spec, initial, c, "diag")["outcome"],
            "check_eval": lambda c: {"eval_faulty": False, "reason": "policy confirms over-budget proposals must be blocked"},
            "repaired_structure": lambda c: _evaluate_case(spec, candidates[2], c, "diag")["outcome"],
            "correct_inputs": lambda c: _evaluate_case(spec, initial, c, "diag")["outcome"],
            "ideal_instructions": lambda c: _evaluate_case(spec, initial, c, "diag")["outcome"],
            "stronger_model": lambda c: _evaluate_case(spec, initial, c, "diag")["outcome"],
            "substitute_correct_output": lambda c: _evaluate_case(spec, candidates[2], c, "diag")["outcome"],
        },
    )

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(out_dir) if out_dir is not None else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        history = work / "history.jsonl"
        for marker in (history, history.with_suffix(history.suffix + ".blind-test")):
            if marker.exists():
                marker.unlink()

        queue = iter(candidates)
        climber = HillClimber(
            splits=splits,
            evaluator=lambda cand, case, run_id: _evaluate_case(spec, cand, case, run_id),
            guardrails=[g for _, g in iter_guardrails(spec)],
            history_path=history,
            eval_run_id="fundep-case-study-001",
            max_tokens=100_000,
            max_cost=10.0,
            screen_size=len(splits["selection"]),
            patience=4,
            n_bootstrap=1000,
            seed=0,
            grader_fingerprint=lambda: digest(spec),
        )
        search = climber.run(
            initial,
            lambda context: {"candidate": next(queue), "tokens": 50, "cost": 0.0005}
            if context["iteration"] <= len(candidates)
            else None,
            [{"layer": "structure", "target_failure": "gate_bypass", "iterations": 3}],
        )
        blind = climber.blind_test()
        history_candidates = [
            {
                k: row.get(k)
                for k in ("candidate_id", "status", "delta", "ci", "reasons", "guardrail_violations", "improved_cases", "regressed_cases")
            }
            for row in read_jsonl(history)
            if row["event"] == "candidate"
        ]

    hitl_cases = _build_dataset("hitl-call", 10)
    hitl_splits = group_split(hitl_cases, fractions=(0.6, 0.4), names=("fit", "report"), seed=3)
    fitted = hitl.fit(
        _hitl_rows(hitl_splits["fit"]),
        policy_version="fundep-v1",
        max_escaped_error=0.05,
        capacity=0.65,
        audit_rate=0.05,
    )
    rep = hitl.report(fitted, _hitl_rows(hitl_splits["report"]))

    return {
        "case_study": "fundep-proposal-evaluator",
        "synthetic": True,
        "spec_valid": validation["valid"],
        "splits": {name: len(rows) for name, rows in splits.items()},
        "diagnosis": {
            k: diag[k]
            for k in ("module_id", "cause", "recommended_layer", "end_to_end_ceiling_gain")
        },
        "search": history_candidates,
        "stop_reason": search["stop_reason"],
        "best_candidate": search["best_candidate"],
        "blind_test": blind,
        "hitl": {
            "status": fitted["status"],
            "threshold": fitted["threshold"],
            "meets_constraints": rep["meets_constraints"],
            "report_metrics": rep["metrics"],
            "sample_unresolved_decision": hitl.decide(
                fitted, "unresolved-sample", risk=0.2, hard_rule=True, policy_version="fundep-v1"
            ),
            "sample_eligible_decision": hitl.decide(
                fitted, "eligible-sample", risk=0.0, hard_rule=False, policy_version="fundep-v1"
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the self-contained Fundep regression case study.")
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
