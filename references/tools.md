# Tools reference

The core requires Python 3.9 or later and uses only the standard library. Run commands from the skill root, and write outputs to a different directory so the bundle stays clean.

```bash
python3 scripts/cli.py demo --out-dir /tmp/eval-demo
python3 scripts/cli.py validate --spec assets/synthetic-spec.json
python3 scripts/cli.py evaluate --spec assets/synthetic-spec.json --records assets/synthetic-records.jsonl --eval-run-id run-001
python3 scripts/cli.py calibrate --records assets/synthetic-judge-test.jsonl --observed-pass-rate 0.85 --production-n 200
python3 scripts/cli.py hitl --fit /tmp/eval-demo/hitl_fit.jsonl --report /tmp/eval-demo/hitl_report.jsonl --policy-version v1 --max-escaped-error 0.10 --capacity 0.5 --audit-rate 0.05
python3 -m unittest discover -s scripts/tests -v
```

## Contract specification — `scripts/evaldesign/spec.py`

Copy `assets/synthetic-spec.json` and replace its contents. The system has one `outcome_kpi`. Set its `source` to `"outcome"` for an independently graded end result supplied in each record, or `"reward"` to use the composed reward. Every KPI needs at least one guardrail. A guardrail has a direction (`higher` or `lower`), an absolute `limit`, and an optional `max_regression` (default 0). It reads either a check (`check_id`) or a value supplied in the record's `guardrails`.

Each check has one `kind`:
- `gate`: binary; any failure sets the reward to zero.
- `deterministic`: score from 0 to 1; contributes partial credit.
- `judge`: binary judge; the calibrated model and prompt versions must match.
- `guardrail`: recorded and used by a guardrail, but not added to the reward.

Missing check results count as failures. `evaluate(spec, record, eval_run_id, module_id="...")` scores one module in isolation; the hill climber refuses isolated results.

## Reward — `scripts/evaldesign/reward.py`

`reward = 0` if any gate fails; otherwise `(1 - w) * deterministic + w * judge`, with `w = reward.judge_weight < 0.5`. Each component is a weighted average of its checks.

- `gepa_evaluator(spec, run, eval_run_id)` returns `(candidate, example) -> (score, {"feedback": ...})`, matching the GEPA `optimize_anything` evaluator.
- `dspy_metric(spec, to_record, eval_run_id, prediction_factory=dspy.Prediction)` matches the DSPy GEPA feedback metric `(gold, pred, trace, pred_name, pred_trace)`. Without a factory it returns a float.
- `trl_reward(spec, to_record, eval_run_id)` returns a function called by TRL's `GRPOTrainer` with `prompts`, `completions`, and additional dataset columns, returning a list of floats.
- `zero_variance_check(groups=...)` reports the share of rollout groups whose rewards are identical.

These framework shapes were checked against source code; the wrappers were tested with local stand-in calls.

## Judge calibration — `scripts/evaldesign/calibration.py`

Pass is positive. `calibrate(records, observed_pass_rate=...)` expects records with `human` and `judge` labels (`Pass`/`Fail`). It returns TPR, TNR, Wilson intervals, and a Rogan–Gladen estimate of the true pass rate with a bootstrap interval. It returns no corrected estimate when `TPR + TNR - 1 <= 0.2`, and marks the correction unstable when many bootstrap resamples are weak.

## Diagnosis — `scripts/evaldesign/diagnosis.py`

`diagnose(case, module_id, probes, repeats=1)` takes callables named `baseline`, `check_eval`, `correct_inputs`, `ideal_instructions`, `stronger_model`, and `substitute_correct_output`, plus the optional `repaired_structure` for corrected routing, control flow, or tool interfaces. `check_eval` returns `{"eval_faulty": bool}`; the others return a score from 0 to 1 or a boolean. The ceiling probe returns an end-to-end score, compared with `case["end_to_end"]` or `baseline_end_to_end`. Use `repeats > 1` for nondeterministic systems. See `scripts/evaldesign/example.py`.

## Hill climbing — `scripts/evaldesign/hillclimb.py`

Create splits with `group_split(records)`. Each case needs `case_id` and `group_id`.

`HillClimber(splits, evaluator, guardrails, history_path, eval_run_id, max_tokens=..., max_cost=...)`:
- `evaluator(candidate, case, eval_run_id)` returns the output of `evaluate`, including `tokens` and/or `cost` when those are budgeted.
- `run(initial, proposer, rounds)` takes rounds such as `{"layer": "structure", "target_failure": "unit_mismatch", "iterations": 5}`. Layers are `structure`, `inputs`, `instructions`, and `model`. A proposal that changes another layer is rejected.
- `proposer(context)` receives the incumbent, dev cases with their results, aggregate selection results, and the archive. Return `{"candidate": ..., "tokens": ..., "cost": ...}`, or `None` to skip. Always report the usage that your budget limits.
- Each candidate is screened on a small subset of the selection split and can stop early. The proposer sees only aggregate screening and selection results. Screening can discard a candidate whose benefit is absent from that subset; increase `screen_size` if needed.
- A round ends after `patience` consecutive non-promotions.
- Pass `grader_fingerprint=lambda: digest(spec)` to abort if the grader changes. This detects changes in the specification; enforce filesystem or permission controls separately so an outer coding agent cannot edit grader code.
- `audit` receives improved and regressed cases. Keep this hook for human review and do not forward its contents to the proposer.
- `blind_test()` can run once. A marker file beside the history persists this lock.

The budget is checked before each call, so a single call can exceed the remaining budget. The final blind test is separate from the search budget.

## Human review — `scripts/evaldesign/hitl.py`

Records contain `case_id`, `risk` (higher means riskier), `is_error` (boolean), and optionally `group_id`, `weight`, `error_cost`, and `hard_rule`. Hard rules always escalate.

The escaped-error rate is the **weighted error rate among automatically accepted cases**. The result also reports escaped errors as a share of all cases. Capacity includes the expected load from random audits. The default strategy minimizes review load; if review and error costs are supplied, the default minimizes expected cost while still respecting the error limit.

`fit(...)` returns `status: "infeasible"` when no threshold works, with a fallback that escalates every case. `report(...)` evaluates the frozen threshold on a disjoint split. `runtime_risk(signals, weights)` accepts only declared runtime signals. `decide(...)` routes a live case and escalates everything if the policy version differs from the one used for fitting.

## Optional adapters — `scripts/evaldesign/adapters.py`

`deepeval_metric`, `mlflow_scorer`, `log_mlflow`, and `annotate_mlflow_trace` import DeepEval or MLflow only when called.
