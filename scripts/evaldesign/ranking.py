"""Fixed-budget disruption ranking experiments."""
from statistics import mean

from .hillclimb import HillClimber
from .monitoring import backtest


def experiment(suite, k, history=None, final=False):
    splits = {"dev": [], "selection": [], "test": []}
    for case in suite["cases"]:
        split = case.get("split", "dev")
        if split not in splits or not case.get("group_id"):
            raise ValueError("expected group_id and dev, selection or test split")
        splits[split].append(case)

    def evaluate(candidate, case, run_id):
        report = backtest(case, k=k, hop_penalty=candidate["structure"]["hop_penalty"])
        if report["recall_at_k"] is None:
            raise ValueError("ranking requires a labeled positive in each incident")
        return {
            "outcome": report["recall_at_k"],
            "guardrails": {"false": report["false_alerts"], "unknown": report["unresolved"],
                           "untraced": 1 - (report["traceability"] or 0)},
            "tokens": 0, "cost": 0, "trace": report["alerts"],
        }

    if not splits["dev"]:
        raise ValueError("development cases required")
    candidates = [{"structure": {"hop_penalty": p}} for p in (0.1, 0, 0.25, 0.5)]
    scores = []
    for candidate in candidates:
        rows = [evaluate(candidate, c, "dev") for c in splits["dev"]]
        scores.append({"candidate": candidate, "recall": mean(r["outcome"] for r in rows),
                       "false_alerts": sum(r["guardrails"]["false"] for r in rows),
                       "misses": [c["case_id"] for c, r in zip(splits["dev"], rows)
                                  if r["outcome"] < 1]})
    result = {"k": k, "development": scores, "selected": candidates[0], "promoted": False}
    if not splits["selection"] and not splits["test"] and not final:
        return result
    if not history:
        raise ValueError("provide --history for grouped evaluation")
    guards = [{"guardrail_id": key, "direction": "lower", "limit": limit}
              for key, limit in (("false", k), ("unknown", k), ("untraced", 0))]
    runner = HillClimber(splits, evaluate, guards, history, f"ranking-k{k}", max_tokens=1,
                         screen_size=len(splits["selection"]))
    ordered = sorted(scores[1:], key=lambda row: (-row["recall"], row["false_alerts"]))
    proposals = iter(row["candidate"] for row in ordered)
    search = runner.run(candidates[0], lambda context: next(proposals, None),
                        [{"layer": "structure", "target_failure": "missed exposure", "iterations": 3}])
    result["selected"] = search["best_candidate"]
    result["selection_gain"] = result["selected"] != candidates[0]
    if final and result["selection_gain"]:
        result["blind"] = runner.blind_test()
        result["promoted"] = result["blind"]["comparison"]["accepted"]
    return result
