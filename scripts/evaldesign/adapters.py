"""Optional DeepEval and MLflow adapters. Both libraries are imported lazily."""
import copy

from .reward import evaluate
from .spec import assert_valid


def deepeval_metric(spec, eval_run_id, threshold=1.0):
    """Create a DeepEval BaseMetric.

    The LLMTestCase must carry the per-check record in metadata["eval_record"].
    """
    from deepeval.metrics import BaseMetric

    frozen = copy.deepcopy(spec)
    assert_valid(frozen)

    class GatedRewardMetric(BaseMetric):
        def __init__(self):
            self.threshold = threshold
            self.score = None
            self.success = None
            self.reason = None
            self.async_mode = False
            self.result = None

        def measure(self, test_case, *args, **kwargs):
            meta = getattr(test_case, "metadata", None) or {}
            if "eval_record" not in meta:
                raise ValueError("LLMTestCase.metadata['eval_record'] is required")
            res = evaluate(frozen, meta["eval_record"], eval_run_id, validate=False)
            self.result = res
            self.score = res["reward"]
            self.success = bool(res["gate_passed"] and res["reward"] >= self.threshold)
            self.reason = res["feedback"]
            return self.score

        async def a_measure(self, test_case, *args, **kwargs):
            return self.measure(test_case, *args, **kwargs)

        def is_successful(self):
            return bool(self.success)

        @property
        def __name__(self):
            return "GatedRewardMetric"

    return GatedRewardMetric()


def mlflow_scorer(spec, eval_run_id):
    """Create an MLflow @scorer.

    Use with predict outputs shaped as per-check records:
        {"case_id", "trace_id", "checks": {...}, ...}
    Returns one Feedback for the reward and one for each module.
    """
    from mlflow.entities import Feedback
    from mlflow.genai.scorers import scorer

    frozen = copy.deepcopy(spec)
    assert_valid(frozen)

    def gated_reward(outputs: dict):
        res = evaluate(frozen, outputs, eval_run_id, validate=False)
        meta = {
            "case_id": str(res["case_id"]),
            "trace_id": str(res["trace_id"]),
            "eval_run_id": str(res["eval_run_id"]),
        }
        out = [Feedback(name="gated_reward", value=float(res["reward"]), rationale=res["feedback"], metadata=meta)]
        for mid, m in res["modules"].items():
            out.append(Feedback(name=f"module.{mid}", value=float(m["score"]),
                                rationale=", ".join(m["failed"]) or "all checks passed",
                                metadata={**meta, "module_id": str(mid)}))
        return out

    return scorer(name="gated_reward")(gated_reward)


def log_mlflow(results, parameters=None, run_name=None):
    """Log evaluation results to MLflow as a run and return the MLflow run id."""
    import mlflow

    results = list(results)
    if not results:
        raise ValueError("no results")
    run_ids = {r["eval_run_id"] for r in results}
    if len(run_ids) != 1:
        raise ValueError("results must come from one eval_run_id")
    eid = run_ids.pop()
    with mlflow.start_run(run_name=run_name or eid) as run:
        mlflow.set_tag("eval_run_id", str(eid))
        if parameters:
            mlflow.log_params({k: str(v) for k, v in parameters.items()})
        metrics = {
            "reward_mean": sum(r["reward"] for r in results) / len(results),
            "outcome_mean": sum(r["outcome"] for r in results) / len(results),
            "gate_pass_rate": sum(bool(r["gate_passed"]) for r in results) / len(results),
        }
        mods = {}
        for r in results:
            for mid, m in r["modules"].items():
                mods.setdefault(mid, []).append(m["score"])
        for mid, vals in mods.items():
            metrics[f"module.{mid}"] = sum(vals) / len(vals)
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"results": results}, "evaluation_results.json")
        return run.info.run_id


def annotate_mlflow_trace(mlflow_trace_id, result):
    """Attach evaluation feedback and identifiers to an existing MLflow trace."""
    import mlflow

    tags = {"eval_run_id": str(result["eval_run_id"]), "case_id": str(result["case_id"]),
            "source_trace_id": str(result["trace_id"])}
    if result.get("first_failed_module"):
        tags["first_failed_module"] = str(result["first_failed_module"])
    for k, v in tags.items():
        mlflow.set_trace_tag(mlflow_trace_id, k, v)
    mlflow.log_feedback(trace_id=mlflow_trace_id, name="gated_reward",
                        value=float(result["reward"]), rationale=result["feedback"], metadata=tags)
    for mid, m in result["modules"].items():
        mlflow.log_feedback(trace_id=mlflow_trace_id, name=f"module.{mid}", value=float(m["score"]),
                            rationale=", ".join(m["failed"]) or "all checks passed",
                            metadata={**tags, "module_id": str(mid)})
