"""JSON contract specification and validator."""
from .common import is_num, read_json

KINDS = {"gate", "deterministic", "judge", "guardrail"}


def _missing(v):
    return v is None or v == "" or v == [] or v == {}


def iter_checks(spec):
    for m in spec.get("modules", []):
        for c in m.get("checks", []):
            yield m.get("module_id"), c
    for c in spec.get("outcome_checks", []):
        yield "_outcome", c


def iter_guardrails(spec):
    outcome = spec.get("outcome_kpi") or {}
    for g in outcome.get("guardrails", []) or []:
        yield "_outcome", g
    for m in spec.get("modules", []):
        for g in m.get("guardrails", []) or []:
            yield m.get("module_id"), g


def validate_spec(spec):
    """Return {"valid": bool, "errors": [...], "warnings": [...]}.

    Strict validation is what the evaluator requires before hill climbing.
    """
    errors, warnings = [], []

    def err(path, msg):
        errors.append(f"{path}: {msg}")

    def need(obj, keys, path):
        if not isinstance(obj, dict):
            err(path, "must be an object")
            return False
        for k in keys:
            if _missing(obj.get(k)):
                err(f"{path}.{k}", "missing required field")
        return True

    if not isinstance(spec, dict):
        return {"valid": False, "errors": ["spec: must be an object"], "warnings": []}

    need(spec, ["system_id", "decision", "baseline", "group_key", "outcome_kpi", "modules", "reward"], "spec")
    if isinstance(spec.get("outcome_kpi"), list):
        err("spec.outcome_kpi", "define exactly one outcome KPI")
    guard_ids = set()

    def check_guards(obj, path):
        guards = obj.get("guardrails")
        if not guards or not isinstance(guards, list):
            err(path, "KPI has no guardrail")
            return
        for i, g in enumerate(guards):
            p = f"{path}.guardrails[{i}]"
            if not need(g, ["guardrail_id", "definition", "direction", "limit"], p):
                continue
            gid = g.get("guardrail_id")
            if gid in guard_ids:
                err(p, f"duplicate guardrail_id {gid!r}")
            guard_ids.add(gid)
            if g.get("direction") not in ("higher", "lower"):
                err(p, "direction must be 'higher' or 'lower'")
            if not is_num(g.get("limit")):
                err(p, "limit must be numeric")
            if "max_regression" in g and (not is_num(g["max_regression"]) or g["max_regression"] < 0):
                err(p, "max_regression must be >= 0")

    outcome = spec.get("outcome_kpi")
    if isinstance(outcome, dict):
        need(outcome, ["kpi_id", "definition", "unit", "target"], "outcome_kpi")
        if outcome.get("direction", "higher") != "higher":
            err("outcome_kpi.direction", "outcome must be higher-is-better; transform lower-is-better measures")
        if outcome.get("source", "reward") not in ("reward", "outcome"):
            err("outcome_kpi.source", "source must be 'reward' or 'outcome'")
        check_guards(outcome, "outcome_kpi")

    modules = spec.get("modules")
    if not isinstance(modules, list):
        modules = []
    module_ids = set()
    for i, m in enumerate(modules):
        p = f"modules[{i}]"
        if not need(m, ["module_id", "purpose", "standalone", "span", "failure_modes", "primary_kpi", "checks", "escalation"], p):
            continue
        mid = m.get("module_id")
        if mid in module_ids or mid == "_outcome":
            err(p, f"duplicate or reserved module_id {mid!r}")
        module_ids.add(mid)
        kpi = m.get("primary_kpi")
        if isinstance(kpi, dict):
            need(kpi, ["definition", "unit", "target", "link_to_outcome"], f"{p}.primary_kpi")
        check_guards(m, p)
        fids = set()
        for j, f in enumerate(m.get("failure_modes") or []):
            fp = f"{p}.failure_modes[{j}]"
            if need(f, ["failure_id", "description", "example_trace_ids"], fp):
                fids.add(f.get("failure_id"))
        for j, c in enumerate(m.get("checks") or []):
            if isinstance(c, dict) and c.get("failure_id") not in fids:
                err(f"{p}.checks[{j}]", f"failure_id {c.get('failure_id')!r} is not a failure mode of this module")
        covered = {c.get("failure_id") for c in (m.get("checks") or []) if isinstance(c, dict)}
        for fid in sorted(x for x in fids - covered if x is not None):
            warnings.append(f"{p}: failure mode {fid!r} has no check")
        for j, e in enumerate(m.get("escalation") or []):
            ep = f"{p}.escalation[{j}]"
            if need(e, ["signal", "rule"], ep) and e.get("runtime") is not True:
                err(ep, "escalation signal must be available at runtime (runtime: true); no gold labels")

    check_ids = set()
    kinds = []
    judge_modes = {}
    try:
        checks = list(iter_checks(spec)) if all(isinstance(m, dict) for m in modules) else []
    except (AttributeError, TypeError):
        checks = []
    for mid, c in checks:
        p = f"checks[{mid}]"
        if not need(c, ["check_id", "kind", "failure_id"], p):
            continue
        cid, kind = c.get("check_id"), c.get("kind")
        p = f"check[{cid}]"
        if cid in check_ids:
            err(p, "duplicate check_id")
        check_ids.add(cid)
        if kind not in KINDS:
            err(p, f"kind must be one of {sorted(KINDS)}")
        kinds.append(kind)
        w = c.get("weight", 1.0)
        if not is_num(w) or w <= 0:
            err(p, "weight must be > 0")
        if kind == "judge":
            j = c.get("judge")
            if not isinstance(j, dict):
                err(p, "judge has no calibration")
                continue
            fm = (mid, c.get("failure_id"))
            if isinstance(c.get("failure_id"), list):
                err(p, "one judge must target one failure mode")
            if j.get("binary") is not True:
                err(p, "judge must be binary Pass/Fail (binary: true)")
            need(j, ["model_version", "prompt_version"], p + ".judge")
            cal = j.get("calibration")
            if not isinstance(cal, dict):
                err(p, "judge has no calibration")
            else:
                if cal.get("split") != "test":
                    err(p, "judge calibration must come from the held-out test split")
                if cal.get("positive_class") != "pass":
                    err(p, "judge calibration positive_class must be 'pass'")
                for k in ("model_version", "prompt_version"):
                    if cal.get(k) != j.get(k):
                        err(p, f"judge calibration {k} does not match the pinned judge; recalibrate")
                for k in ("tpr", "tnr"):
                    v = cal.get(k)
                    if not is_num(v) or not 0 <= v <= 1:
                        err(p, f"judge calibration {k} missing or invalid")
                    elif v <= 0.8:
                        err(p, f"judge calibration {k}={v} is too low (heuristic minimum: > 0.80)")
            if fm in judge_modes:
                warnings.append(f"{p}: another judge already targets the same failure mode")
            judge_modes[fm] = cid

    for mid, g in iter_guardrails(spec) if all(isinstance(m, dict) for m in modules) else []:
        if isinstance(g, dict) and g.get("check_id") is not None and g.get("check_id") not in check_ids:
            err(f"guardrail[{g.get('guardrail_id')}]", f"unknown check_id {g.get('check_id')!r}")

    if "gate" not in kinds:
        warnings.append("spec: no hard gate defined")
    if "deterministic" not in kinds:
        err("spec", "at least one deterministic scored check is required")
    reward = spec.get("reward")
    if isinstance(reward, dict):
        cap = reward.get("judge_weight", 0.0)
        if not is_num(cap) or not 0 <= cap < 0.5:
            err("reward.judge_weight", "must be in [0, 0.5) so judges cannot outweigh deterministic checks")
        elif "judge" in kinds and cap == 0:
            warnings.append("reward.judge_weight is 0; judge checks will only produce feedback")
    return {"valid": not errors, "errors": errors, "warnings": warnings}


def load_spec(path, strict=True):
    spec = read_json(path)
    if strict:
        assert_valid(spec)
    return spec


def assert_valid(spec):
    v = validate_spec(spec)
    if not v["valid"]:
        raise ValueError("invalid spec:\n- " + "\n- ".join(v["errors"]))
    return v
