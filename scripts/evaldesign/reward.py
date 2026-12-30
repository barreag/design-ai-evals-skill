"""Gated reward, per-module results, and optimizer/training adapters."""
import copy
from collections import defaultdict

from .common import is_num, require_unit
from .spec import assert_valid, iter_checks, iter_guardrails


def _parse(value, cid):
    if isinstance(value, dict):
        if "score" not in value:
            raise ValueError(f"check {cid!r}: result needs 'score'")
        return require_unit(value["score"], cid), str(value.get("reason", "")), value
    return require_unit(value, cid), "", {}


def evaluate(spec, record, eval_run_id, module_id=None, validate=True):
    """Turn per-check results into a gated reward.

    record: {"case_id", "trace_id", "checks": {check_id: bool | float | {"score", "reason"}},
             "group_id"?, "outcome"?, "guardrails"?: {...}, "tokens"?, "cost"?}
    Missing checks fail closed. With module_id, score only that module (isolated test);
    the result is marked so it cannot be used as an end-to-end outcome.
    """
    if validate:
        assert_valid(spec)
    for k in ("case_id", "trace_id"):
        if record.get(k) in (None, ""):
            raise ValueError(f"record missing {k}")
    if not eval_run_id:
        raise ValueError("eval_run_id is required")
    modules_declared = [m["module_id"] for m in spec["modules"]]
    if module_id is not None and module_id not in modules_declared:
        raise ValueError(f"unknown module_id {module_id!r}")

    declared = list(iter_checks(spec))
    known = {c["check_id"] for _, c in declared}
    given = record.get("checks") or {}
    unknown = set(given) - known
    if unknown:
        raise ValueError(f"unknown check ids: {sorted(unknown)}")

    checks = [(m, c) for m, c in declared if module_id is None or m == module_id]
    parsed, modules = {}, {}
    lines, failed_gates = [], []
    for mid, c in checks:
        cid = c["check_id"]
        if cid not in given or given[cid] is None:
            score, reason, extra = 0.0, "missing check result", {}
        else:
            score, reason, extra = _parse(given[cid], cid)
        kind = c["kind"]
        if kind in ("gate", "judge") and score not in (0.0, 1.0):
            raise ValueError(f"check {cid!r} ({kind}) must be binary")
        if kind == "judge" and cid in given and given[cid] is not None:
            j = c["judge"]
            # Every judge result must identify the pinned judge that produced it.
            if extra.get("judge_model_version") != j["model_version"] or extra.get("judge_prompt_version") != j["prompt_version"]:
                raise ValueError(f"check {cid!r}: judge result does not match pinned judge versions")
        parsed[cid] = score
        m = modules.setdefault(mid, {"checks": {}, "failed": [], "_det": [0.0, 0.0], "_judge": [0.0, 0.0], "_gate": False})
        m["checks"][cid] = score
        w = c.get("weight", 1.0)
        if kind == "deterministic":
            m["_det"][0] += w * score
            m["_det"][1] += w
        elif kind == "judge":
            m["_judge"][0] += w * score
            m["_judge"][1] += w
        elif kind == "gate" and score < 1:
            m["_gate"] = True
            failed_gates.append(cid)
        if score < 1:
            m["failed"].append(cid)
            msg = f"[{mid}/{c['failure_id']}] {cid} ({kind}) = {score:.2f}"
            lines.append(msg + (f": {reason}" if reason else "."))

    jw_declared = float(spec["reward"].get("judge_weight", 0.0))

    def combine(states):
        ds = sum(s["_det"][0] for s in states)
        dw = sum(s["_det"][1] for s in states)
        js = sum(s["_judge"][0] for s in states)
        jw = sum(s["_judge"][1] for s in states)
        det = ds / dw if dw else None
        jud = js / jw if jw else None
        if det is None:
            return (None if jud is None else jud), det, jud, 0.0
        if jud is None:
            return det, det, jud, 0.0
        return (1 - jw_declared) * det + jw_declared * jud, det, jud, jw_declared * jud

    states = list(modules.values())
    score, det, jud, judge_part = combine(states)
    if score is None:
        score = 1.0 if not failed_gates else 0.0
    gated = bool(failed_gates)
    reward = 0.0 if gated else score

    out_modules = {}
    for mid in (modules_declared if module_id is None else [module_id]) + (["_outcome"] if "_outcome" in modules else []):
        s = modules.get(mid)
        if s is None:
            continue
        ms, md, mj, _ = combine([s])
        out_modules[mid] = {
            "score": 0.0 if s["_gate"] else (ms if ms is not None else (0.0 if s["failed"] else 1.0)),
            "deterministic": md,
            "judge": mj,
            "gate_passed": not s["_gate"],
            "checks": s["checks"],
            "failed": s["failed"],
        }

    guardrails = {}
    supplied = record.get("guardrails") or {}
    declared_guards = list(iter_guardrails(spec))
    unknown_g = set(supplied) - {g["guardrail_id"] for _, g in declared_guards}
    if unknown_g:
        raise ValueError(f"unknown guardrail ids: {sorted(unknown_g)}")
    for mid, g in declared_guards:
        if module_id is not None and mid != module_id:
            continue
        gid = g["guardrail_id"]
        if g.get("check_id") is not None:
            cid = g["check_id"]
            if cid not in parsed:
                score, _, _ = _parse(given.get(cid) if given.get(cid) is not None else 0, cid)
                parsed[cid] = score
            guardrails[gid] = parsed[cid]
        elif gid in supplied:
            if not is_num(supplied[gid]):
                raise ValueError(f"guardrail {gid!r} must be numeric")
            guardrails[gid] = float(supplied[gid])
        else:
            raise ValueError(f"missing guardrail {gid!r}")

    source = spec["outcome_kpi"].get("source", "reward")
    if module_id is not None:
        outcome = reward
    elif source == "outcome":
        if "outcome" not in record:
            raise ValueError("record missing independently graded 'outcome'")
        if not is_num(record["outcome"]):
            raise ValueError("outcome must be numeric")
        outcome = float(record["outcome"])
        if gated:
            outcome = 0.0
    else:
        outcome = reward

    if gated:
        lines.insert(0, "Hard gate failed; reward is 0: " + ", ".join(failed_gates) + ".")
    if not lines:
        lines.append("All checks passed.")
    first_failed = next((mid for mid, m in out_modules.items() if m["failed"]), None)
    result = {
        "case_id": record["case_id"],
        "trace_id": record["trace_id"],
        "eval_run_id": eval_run_id,
        "group_id": record.get("group_id", record["case_id"]),
        "scope": "end_to_end" if module_id is None else "module",
        "reward": reward,
        "outcome": outcome,
        "deterministic_score": det,
        "judge_score": jud,
        "judge_contribution": 0.0 if gated else judge_part,
        "gate_passed": not gated,
        "failed_gates": failed_gates,
        "modules": out_modules,
        "first_failed_module": first_failed,
        "guardrails": guardrails,
        "feedback": "\n".join(lines),
        "tokens": record.get("tokens", 0),
        "cost": record.get("cost", 0),
    }
    return result


def zero_variance_check(groups=None, rewards=None, group_size=None, threshold=0.5, tol=1e-8):
    """Share of GRPO groups with (near) zero reward variance.

    Pass a list of reward lists, or a flat reward list plus group_size.
    """
    if groups is None:
        if rewards is None or not group_size or group_size < 2:
            raise ValueError("provide groups or a flat rewards list and group_size >= 2")
        if len(rewards) % group_size:
            raise ValueError("number of rewards is not divisible by group_size")
        groups = [list(rewards[i:i + group_size]) for i in range(0, len(rewards), group_size)]
    if not groups:
        raise ValueError("no groups")
    zero = []
    all_zero = 0
    for i, g in enumerate(groups):
        if len(g) < 2:
            raise ValueError("each group needs at least two rewards")
        if any(not is_num(x) for x in g):
            raise ValueError("rewards must be finite numbers")
        if max(g) - min(g) <= tol:
            zero.append(i)
            if max(abs(x) for x in g) <= tol:
                all_zero += 1
    share = len(zero) / len(groups)
    return {
        "groups": len(groups),
        "zero_variance_groups": len(zero),
        "zero_variance_share": share,
        "all_zero_groups": all_zero,
        "indices": zero,
        "warn": share >= threshold,
        "threshold": threshold,
    }


def first_failing_module(steps):
    """Given ordered steps [{"module_id", "failed": bool}], return the first failing module."""
    for s in steps:
        if s.get("failed"):
            return s["module_id"]
    return None


def summarize_failures(annotations):
    """Count confirmed failure annotations per (module_id, failure_id)."""
    counts = defaultdict(set)
    ignored = defaultdict(set)
    for a in annotations:
        if a.get("failure_id"):
            counts[(a.get("module_id"), a["failure_id"])].add(a["trace_id"])
        if a.get("ignored_rule"):
            ignored[(a.get("module_id"), a["ignored_rule"])].add(a["trace_id"])
    return {
        "failures": [
            {"module_id": m, "failure_id": f, "count": len(t), "example_trace_ids": sorted(t)[:3]}
            for (m, f), t in sorted(counts.items(), key=lambda kv: -len(kv[1]))
        ],
        "move_to_code": [
            {"module_id": m, "rule": r, "count": len(t)}
            for (m, r), t in sorted(ignored.items(), key=lambda kv: -len(kv[1]))
            if len(t) >= 3
        ],
    }


# ---- Framework-shaped adapters -------------------------------------------------

def gepa_evaluator(spec, run, eval_run_id, feedback=True):
    """GEPA optimize_anything shape: (candidate, example) -> (score, info).

    run(candidate, example) must return a record with per-check results.
    Pass only dev examples to an optimizer; this wrapper cannot know the split.
    """
    frozen = copy.deepcopy(spec)
    assert_valid(frozen)

    def evaluator(candidate, example=None):
        res = evaluate(frozen, run(candidate, example), eval_run_id, validate=False)
        if not feedback:
            return res["reward"], {}
        return res["reward"], {"feedback": res["feedback"]}

    return evaluator


def dspy_metric(spec, to_record, eval_run_id, prediction_factory=None):
    """DSPy metric shape. GEPA calls (gold, pred, trace, pred_name, pred_trace).

    to_record(gold, pred) -> per-check record.
    If prediction_factory is given, returns prediction_factory(score=..., feedback=...);
    pass dspy.Prediction to return a real DSPy prediction.
    """
    frozen = copy.deepcopy(spec)
    assert_valid(frozen)

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        res = evaluate(frozen, to_record(gold, pred), eval_run_id, validate=False)
        if prediction_factory is not None:
            return prediction_factory(score=res["reward"], feedback=res["feedback"])
        return res["reward"]

    return metric


def trl_reward(spec, to_record, eval_run_id):
    """TRL GRPOTrainer reward shape. Returns one float per completion.

    to_record(prompt, completion, index, kwargs) -> per-check record.
    """
    frozen = copy.deepcopy(spec)
    assert_valid(frozen)

    def eval_reward(prompts, completions, **kwargs):
        if len(prompts) != len(completions):
            raise ValueError("prompts and completions differ in length")
        out = []
        for i, (p, c) in enumerate(zip(prompts, completions)):
            out.append(float(evaluate(frozen, to_record(p, c, i, kwargs), eval_run_id, validate=False)["reward"]))
        return out

    return eval_reward
