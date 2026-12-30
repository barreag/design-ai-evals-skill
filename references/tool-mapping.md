# Default tool mapping: DeepEval and MLflow

Other stacks can implement the same contracts. Keep the identifiers and the data splits unchanged if you switch tools.

| Step | Default implementation |
|---|---|
| Trace the system and each module | MLflow `mlflow.start_span(name=...)` or `@mlflow.trace`, or framework autologging. Store `trace_id`, `eval_run_id`, and `module_id`. Avoid duplicating the same instrumentation in two tracers. |
| Record error analysis | Save human open notes with `mlflow.log_feedback` and a human `AssessmentSource`; save ground truth with `mlflow.log_expectation`; store the failure mode and first failing module with `mlflow.set_trace_tag`. |
| Objective checks | DeepEval custom `BaseMetric`, or the checks recorded for `adapters.deepeval_metric`. |
| Binary semantic judges | DeepEval `GEval` with explicit evaluation steps and `strict_mode=True`, or MLflow `make_judge(..., feedback_value_type=bool)`. Pin model and prompt versions. |
| Score saved check records | `adapters.deepeval_metric(spec, eval_run_id)`; put the per-check record in `LLMTestCase.metadata["eval_record"]`. `adapters.mlflow_scorer(spec, eval_run_id)` reads the same record from `outputs`. |
| Log and rerun | `adapters.log_mlflow(results)` logs an MLflow run. `adapters.annotate_mlflow_trace(mlflow_trace_id, result)` attaches feedback to a trace. |
| Regression tests | Run deterministic checks in pytest, or use DeepEval `assert_test`. |
| Human review | Return reviewer decisions to the same trace. In open-source MLflow, use feedback, expectations, and trace tags. |

The bundled adapters were run with MLflow 3.19.0 and DeepEval 4.3.7.
