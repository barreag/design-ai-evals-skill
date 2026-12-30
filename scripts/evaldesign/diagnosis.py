"""Controlled replay probes for diagnosing one failing module."""
import copy
from collections import Counter

from .common import require_unit

PROBES = {
    "correct_inputs": "inputs",
    "ideal_instructions": "instructions",
    "stronger_model": "model",
}
OPTIONAL_PROBES = {"repaired_structure": "structure"}
INTERVENTIONS = {**OPTIONAL_PROBES, **PROBES}
CEILING = "substitute_correct_output"
ALL = ("check_eval", *PROBES, CEILING)


def _score(v):
    if isinstance(v, dict):
        if "passed" in v and "score" not in v:
            if not isinstance(v["passed"], bool):
                raise ValueError("passed must be boolean")
            return float(v["passed"])
        v = v.get("score")
    return require_unit(v, "probe score")


def diagnose(case, module_id, probes, repeats=1, pass_threshold=1.0, min_ceiling_gain=0.05):
    """Run independent, one-change-at-a-time probes.

    probes is a dict of callables receiving a deep copy of the case:
      baseline                  replay the failing module unchanged -> score/bool
      check_eval                re-check the eval -> {"eval_faulty": bool, "reason": str}
      repaired_structure        (optional) replay with corrected routing, control flow, or tools
      correct_inputs            replay with correct upstream input/context/tools
      ideal_instructions        replay with ideal instructions
      stronger_model            replay with a stronger model
      substitute_correct_output run downstream with a correct module output -> end-to-end score
      baseline_end_to_end       (optional) original end-to-end score; otherwise case["end_to_end"]
    Every other intervention is independent of the others.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    unknown = set(probes) - set(ALL) - set(OPTIONAL_PROBES) - {"baseline", "baseline_end_to_end"}
    if unknown:
        raise ValueError(f"unknown probes: {sorted(unknown)}")
    results = {}
    errors = {}
    missing = [p for p in ("baseline", *ALL) if p not in probes]

    def run(name):
        fn = probes[name]
        try:
            return [fn(copy.deepcopy(case)) for _ in range(repeats)]
        except Exception as e:  # a failed probe must not be treated as evidence
            errors[name] = f"{type(e).__name__}: {e}"
            return None

    eval_check = None
    if "check_eval" in probes:
        try:
            v = probes["check_eval"](copy.deepcopy(case))
            if not isinstance(v, dict) or not isinstance(v.get("eval_faulty"), bool):
                raise ValueError("check_eval must return {'eval_faulty': bool}")
            eval_check = v
        except Exception as e:
            errors["check_eval"] = f"{type(e).__name__}: {e}"

    out = {
        "case_id": case.get("case_id"),
        "trace_id": case.get("trace_id"),
        "module_id": module_id,
        "cause": "inconclusive",
        "recommended_layer": None,
        "fixed_by": [],
        "probes": results,
        "missing_probes": missing,
        "errors": errors,
        "eval_check": eval_check,
        "end_to_end_ceiling_gain": None,
        "reasons": [],
    }

    def measure(name):
        if name not in probes:
            return
        vals = run(name)
        if vals is None:
            return
        try:
            scores = [_score(v) for v in vals]
        except ValueError as e:
            errors[name] = str(e)
            return
        results[name] = {
            "mean": sum(scores) / len(scores),
            "scores": scores,
            "all_passed": all(s >= pass_threshold for s in scores),
            "any_passed": any(s >= pass_threshold for s in scores),
        }

    if eval_check and eval_check["eval_faulty"]:
        out.update(cause="eval", recommended_layer="grader")
        out["reasons"].append("the eval itself is faulty; fix and recheck the grader before changing the system")
        return out

    for name in ("baseline", *INTERVENTIONS, CEILING):
        measure(name)

    if CEILING in results:
        base_e2e = case.get("end_to_end")
        if "baseline_end_to_end" in probes:
            measure("baseline_end_to_end")
            base_e2e = results.get("baseline_end_to_end", {}).get("mean")
        if base_e2e is not None:
            out["end_to_end_ceiling_gain"] = results[CEILING]["mean"] - require_unit(base_e2e, "baseline end-to-end")

    base = results.get("baseline")
    if base is None:
        out["reasons"].append("baseline replay is missing or failed to run")
        return out
    if base["any_passed"]:
        out["reasons"].append("the original failure did not reproduce consistently")
        return out
    if eval_check is None:
        out["reasons"].append("the eval was not verified; check it before acting on other probes")
        return out

    fixed = [p for p in INTERVENTIONS if p in results and results[p]["all_passed"]]
    partial = [p for p in INTERVENTIONS if p in results and not results[p]["all_passed"] and results[p]["any_passed"]]
    out["fixed_by"] = fixed
    if partial:
        out["reasons"].append("inconsistent results for: " + ", ".join(partial))
        return out

    # A stronger model often also overcomes another defect. If another probe fixes
    # the failure and the stronger model fixes it too, prefer the cheaper structural
    # or instruction fix, but report the overlap.
    non_model = [p for p in fixed if p != "stronger_model"]
    if len(non_model) == 1:
        chosen = INTERVENTIONS[non_model[0]]
        out["cause"] = chosen
        out["recommended_layer"] = chosen
        if "stronger_model" in fixed:
            out["reasons"].append("a stronger model also fixed it; prefer the non-model fix first")
    elif not non_model and fixed == ["stronger_model"]:
        out["cause"] = "model"
        out["recommended_layer"] = "model"
    elif len(non_model) > 1:
        out["reasons"].append("more than one independent intervention fixed the failure: " + ", ".join(non_model))
        return out
    else:
        out["reasons"].append("no single intervention fixed the failure; the layers may interact")
        return out

    if any(p not in results for p in PROBES) or any(p in errors for p in OPTIONAL_PROBES):
        out["reasons"].append("some intervention probes were missing or errored")
        out["cause"] = "inconclusive"
        out["recommended_layer"] = None
        return out

    gain = out["end_to_end_ceiling_gain"]
    if gain is not None and gain < min_ceiling_gain:
        out["low_priority"] = True
        out["reasons"].append("substituting a correct module output barely improves the end-to-end result")
    else:
        out["low_priority"] = False
    return out


def summarize_diagnoses(diagnoses):
    """Aggregate diagnoses and order the recommended layers: structure/inputs first."""
    counts = Counter(d["cause"] for d in diagnoses if not d.get("low_priority"))
    order = ["grader", "structure", "inputs", "instructions", "model"]
    layers = {"eval": "grader", "structure": "structure", "inputs": "inputs", "instructions": "instructions", "model": "model"}
    mapped = Counter()
    for c, n in counts.items():
        if c in layers:
            mapped[layers[c]] += n
    return {
        "counts": dict(Counter(d["cause"] for d in diagnoses)),
        "recommended_order": [layer for layer in order if mapped[layer]],
    }
