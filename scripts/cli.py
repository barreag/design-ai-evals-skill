"""Command-line interface. Usage: python3 scripts/cli.py --help"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaldesign import calibration, evidence, hitl, monitoring
from evaldesign.common import read_json, read_jsonl, write_jsonl
from evaldesign.hillclimb import group_split
from evaldesign.reward import evaluate, zero_variance_check
from evaldesign.spec import load_spec, validate_spec


def _print(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def main(argv=None):
    p = argparse.ArgumentParser(description="Define and run evaluation functions.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("validate", help="validate an evaluation spec")
    s.add_argument("--spec", required=True)

    s = sub.add_parser("evaluate", help="score per-check records (JSONL)")
    s.add_argument("--spec", required=True)
    s.add_argument("--records", required=True)
    s.add_argument("--eval-run-id", required=True)
    s.add_argument("--module-id")
    s.add_argument("--out")

    s = sub.add_parser("calibrate", help="calibrate a binary judge; Pass is the positive class")
    s.add_argument("--records", required=True, help="JSONL with human, judge, and optional split")
    s.add_argument("--split", default="test")
    s.add_argument("--observed-pass-rate", type=float)
    s.add_argument("--production-n", type=int)

    s = sub.add_parser("split", help="split records by group")
    s.add_argument("--records", required=True)
    s.add_argument("--group-key", default="group_id")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out-dir", required=True)

    s = sub.add_parser("hitl", help="fit a HITL threshold and report it on another split")
    s.add_argument("--fit", required=True)
    s.add_argument("--report", required=True)
    s.add_argument("--policy-version", required=True)
    s.add_argument("--max-escaped-error", type=float, default=0.05)
    s.add_argument("--upper-bound", action="store_true")
    s.add_argument("--capacity", type=float, default=1.0)
    s.add_argument("--audit-rate", type=float, default=0.05)
    s.add_argument("--strategy", choices=["auto", "min_review", "min_cost"], default="auto")
    s.add_argument("--review-cost", type=float)
    s.add_argument("--error-cost", type=float)
    s.add_argument("--out")

    s = sub.add_parser("variance", help="check GRPO groups for zero reward variance")
    s.add_argument("--rewards", required=True, help="JSON list of reward lists")

    s = sub.add_parser("demo", help="run the synthetic offline example")
    s.add_argument("--out-dir", required=True)

    s = sub.add_parser("evidence", help="Audit a research run without answer labels")
    s.add_argument("--run", required=True)

    s = sub.add_parser("backtest", help="Replay a dated disruption or suite")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--case")
    g.add_argument("--suite")
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--min-level", choices=list(monitoring.LEVELS), default="speculative")

    s = sub.add_parser("rank-search", help="Tune hop penalty on grouped disruption cases")
    s.add_argument("--suite", required=True)
    s.add_argument("--k", type=int, default=3)
    s.add_argument("--history")
    s.add_argument("--final", action="store_true")

    a = p.parse_args(argv)
    try:
        if a.command == "rank-search":
            from evaldesign.ranking import experiment
            _print(experiment(read_json(a.suite), a.k, a.history, a.final))
            return 0
        if a.command == "backtest":
            if a.suite:
                _print(monitoring.backtest_suite(read_json(a.suite), k=a.k, min_level=a.min_level))
            else:
                _print(monitoring.backtest(read_json(a.case), k=a.k, min_level=a.min_level))
            return 0
        if a.command == "evidence":
            _print(evidence.audit(read_json(a.run)))
            return 0
        if a.command == "validate":
            v = validate_spec(read_json(a.spec))
            _print(v)
            return 0 if v["valid"] else 1
        if a.command == "evaluate":
            spec = load_spec(a.spec)
            rows = [evaluate(spec, r, a.eval_run_id, module_id=a.module_id, validate=False)
                    for r in read_jsonl(a.records)]
            if a.out:
                write_jsonl(a.out, rows)
            else:
                _print(rows)
            return 0
        if a.command == "calibrate":
            _print(calibration.calibrate(read_jsonl(a.records), a.observed_pass_rate,
                                         split=a.split, production_n=a.production_n))
            return 0
        if a.command == "split":
            sp = group_split(read_jsonl(a.records), group_key=a.group_key, seed=a.seed)
            for name, rows in sp.items():
                write_jsonl(Path(a.out_dir) / f"{name}.jsonl", rows)
            _print({name: len(rows) for name, rows in sp.items()})
            return 0
        if a.command == "hitl":
            f = hitl.fit(read_jsonl(a.fit), a.policy_version, max_escaped_error=a.max_escaped_error,
                         use_upper_bound=a.upper_bound, capacity=a.capacity, strategy=a.strategy,
                         review_cost=a.review_cost, error_cost=a.error_cost, audit_rate=a.audit_rate)
            rep = hitl.report(f, read_jsonl(a.report))
            if a.out:
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                Path(a.out).write_text(json.dumps(f, indent=2), encoding="utf-8")
            _print({"status": f["status"], "message": f["message"], "strategy": f["strategy"],
                    "threshold": f["threshold"], "fit": f["fit_metrics"], "report": rep})
            return 0 if f["feasible"] else 2
        if a.command == "variance":
            _print(zero_variance_check(groups=read_json(a.rewards)))
            return 0
        if a.command == "demo":
            from evaldesign.example import run_example
            summary = run_example(a.out_dir)
            _print({k: summary[k] for k in ("synthetic", "spec_valid", "splits", "diagnosis", "search",
                                            "stop_reason", "blind_test")})
            print(f"Full synthetic results: {Path(a.out_dir) / 'summary.json'}")
            return 0
    except (ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
