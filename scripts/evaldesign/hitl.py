"""Fit and report human-in-the-loop escalation thresholds.

Risk score: higher means more likely to be an error. Escalate when a hard rule
fires or risk >= threshold.
"""
import hashlib
import math

from .common import is_num, wilson

_ALL = "escalate_all"


def _prepare(records):
    if not records:
        raise ValueError("no HITL records")
    out = []
    seen = set()
    for i, r in enumerate(records):
        cid = str(r.get("case_id", i))
        if cid in seen:
            raise ValueError(f"duplicate case_id {cid!r}")
        seen.add(cid)
        risk = r.get("risk")
        if not is_num(risk):
            raise ValueError(f"case {cid}: risk must be a finite number")
        e = r.get("is_error")
        if not isinstance(e, bool):
            raise ValueError(f"case {cid}: is_error must be true or false")
        w = r.get("weight", 1.0)
        if not is_num(w) or w <= 0:
            raise ValueError(f"case {cid}: weight must be > 0")
        hard = r.get("hard_rule", False)
        if not isinstance(hard, bool):
            raise ValueError(f"case {cid}: hard_rule must be true or false")
        ec = r.get("error_cost")
        if ec is not None and (not is_num(ec) or ec < 0):
            raise ValueError(f"case {cid}: error_cost must be >= 0")
        out.append({"case_id": cid, "group_id": r.get("group_id"), "risk": float(risk),
                    "is_error": e, "weight": float(w), "hard_rule": hard, "error_cost": ec})
    return out


def _escalate(r, threshold):
    if r["hard_rule"] or threshold is None:
        return True
    return r["risk"] >= threshold


def _metrics(rs, threshold, audit_rate=0.0, confidence=0.95, costs=None):
    total_w = sum(r["weight"] for r in rs)
    esc = [r for r in rs if _escalate(r, threshold)]
    acc = [r for r in rs if not _escalate(r, threshold)]
    acc_w = sum(r["weight"] for r in acc)
    esc_w = total_w - acc_w
    err_acc = sum(r["weight"] for r in acc if r["is_error"])
    err_esc = sum(r["weight"] for r in esc if r["is_error"])
    err_all = err_acc + err_esc
    risk = err_acc / acc_w if acc_w else 0.0
    if acc_w:
        n_eff = acc_w * acc_w / sum(r["weight"] ** 2 for r in acc)
        upper = wilson(risk, n_eff, confidence, one_sided=True)[1]
    else:
        upper = 0.0
    review = esc_w / total_w
    # Expected additional review load from random audits of accepted cases.
    total_review = review + audit_rate * (1 - review)
    m = {
        "threshold": threshold,
        "escalate_all": threshold is None,
        "n": len(rs),
        "coverage": acc_w / total_w,
        "review_load": review,
        "expected_review_load_with_audit": total_review,
        # Primary definition: error rate among automatically accepted cases.
        "escaped_error_rate": risk,
        "escaped_error_upper": upper,
        "escaped_error_share_of_all": err_acc / total_w,
        "escalation_recall": err_esc / err_all if err_all else None,
        "escalation_precision": err_esc / esc_w if esc_w else None,
        "accepted_count": len(acc),
        "escalated_count": len(esc),
    }
    if costs is not None:
        review_cost = costs["review_cost"]
        human_remaining = costs.get("human_error_rate", 0.0)
        total = 0.0
        for r in rs:
            e_cost = r["error_cost"] if r["error_cost"] is not None else costs["error_cost"]
            if _escalate(r, threshold):
                p_review = 1.0
            else:
                p_review = audit_rate
            # An audited or escalated case is reviewed; the reviewer may still miss the error.
            if r["is_error"]:
                loss = e_cost * ((1 - p_review) + p_review * human_remaining)
            else:
                loss = 0.0
            total += r["weight"] * (p_review * review_cost + loss)
        m["expected_cost_per_case"] = total / total_w
    return m


def _thresholds(rs):
    vals = sorted({r["risk"] for r in rs if not r["hard_rule"]})
    # None = escalate everything (also used when all remaining cases are hard-rule cases).
    # The largest threshold: accept every non-hard-rule case.
    candidates = []
    if vals:
        candidates.append(math.nextafter(vals[-1], math.inf))
        candidates.extend(reversed(vals))
    else:
        candidates.append(0.0)
    return candidates


def risk_coverage(records, confidence=0.95, audit_rate=0.0):
    rs = _prepare(records)
    curve = [_metrics(rs, t, audit_rate, confidence) for t in _thresholds(rs)]
    curve.append(_metrics(rs, None, audit_rate, confidence))
    return curve


def fit(records, policy_version, max_escaped_error=0.05, use_upper_bound=False,
        confidence=0.95, capacity=1.0, strategy="auto", review_cost=None,
        error_cost=None, human_error_rate=0.0, audit_rate=0.0):
    """Fit a threshold.

    strategy:
      min_review: lowest review load satisfying max_escaped_error
      min_cost:   minimum expected cost; still respects max_escaped_error if it is not None
      auto:       min_cost when both review_cost and error costs are supplied, else min_review
    Escalate-all is never reported as a useful feasible operating point unless it is the only option;
    if accepting some cases is impossible, status is "infeasible".
    """
    rs = _prepare(records)
    if not policy_version:
        raise ValueError("policy_version is required")
    if max_escaped_error is not None and (not is_num(max_escaped_error) or not 0 <= max_escaped_error <= 1):
        raise ValueError("max_escaped_error must be in [0, 1]")
    if not is_num(capacity) or not 0 <= capacity <= 1:
        raise ValueError("capacity must be in [0, 1]")
    if not is_num(audit_rate) or not 0 <= audit_rate <= 1:
        raise ValueError("audit_rate must be in [0, 1]")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if strategy not in ("auto", "min_review", "min_cost"):
        raise ValueError("unknown strategy")
    per_case_costs = all(r["error_cost"] is not None for r in rs)
    have_costs = review_cost is not None and (error_cost is not None or per_case_costs)
    if strategy == "auto":
        strategy = "min_cost" if have_costs else "min_review"
    costs = None
    if have_costs:
        for name, v in (("review_cost", review_cost), ("error_cost", error_cost or 0.0)):
            if not is_num(v) or v < 0:
                raise ValueError(f"{name} must be >= 0")
        if not is_num(human_error_rate) or not 0 <= human_error_rate <= 1:
            raise ValueError("human_error_rate must be in [0, 1]")
        costs = {"review_cost": review_cost, "error_cost": error_cost if error_cost is not None else 0.0,
                 "human_error_rate": human_error_rate}
    elif strategy == "min_cost":
        raise ValueError("min_cost requires review_cost and error costs")
    if strategy == "min_review" and max_escaped_error is None:
        raise ValueError("min_review requires max_escaped_error")

    curve = [_metrics(rs, t, audit_rate, confidence, costs) for t in _thresholds(rs)]

    def feasible(m):
        if m["accepted_count"] == 0:
            return False
        risk = m["escaped_error_upper"] if use_upper_bound else m["escaped_error_rate"]
        if max_escaped_error is not None and risk > max_escaped_error + 1e-12:
            return False
        return m["expected_review_load_with_audit"] <= capacity + 1e-12

    ok = [m for m in curve if feasible(m)]
    if not ok:
        chosen = _metrics(rs, None, audit_rate, confidence, costs)
        status = "infeasible"
    elif strategy == "min_cost":
        chosen = min(ok, key=lambda m: (m["expected_cost_per_case"], m["review_load"]))
        status = "ok"
    else:
        chosen = min(ok, key=lambda m: (m["review_load"], m["escaped_error_rate"]))
        status = "ok"

    return {
        "status": status,
        "feasible": status == "ok",
        "message": ("threshold fitted" if status == "ok" else
                    "no threshold meets the error and capacity constraints; fallback is to escalate every case, which may itself exceed capacity"),
        "strategy": strategy,
        "policy_version": policy_version,
        "threshold": chosen["threshold"],
        "escalate_all": chosen["threshold"] is None,
        "audit_rate": audit_rate,
        "constraints": {
            "max_escaped_error": max_escaped_error,
            "use_upper_bound": use_upper_bound,
            "confidence": confidence,
            "capacity": capacity,
        },
        "costs": costs,
        "fit_metrics": chosen,
        "fit_case_ids": [r["case_id"] for r in rs],
        "fit_group_ids": sorted({str(r["group_id"]) for r in rs if r["group_id"] is not None}),
        "curve": curve,
    }


def report(fitted, records):
    """Evaluate a frozen threshold on a different labeled split."""
    rs = _prepare(records)
    overlap = {r["case_id"] for r in rs} & set(fitted["fit_case_ids"])
    goverlap = {str(r["group_id"]) for r in rs if r["group_id"] is not None} & set(fitted["fit_group_ids"])
    if overlap or goverlap:
        raise ValueError(f"report split overlaps fit split ({len(overlap)} cases, {len(goverlap)} groups)")
    c = fitted["constraints"]
    m = _metrics(rs, None if fitted["escalate_all"] else fitted["threshold"],
                 fitted["audit_rate"], c["confidence"], fitted["costs"])
    risk = m["escaped_error_upper"] if c["use_upper_bound"] else m["escaped_error_rate"]
    checks = {
        "error_ok": c["max_escaped_error"] is None or risk <= c["max_escaped_error"] + 1e-12,
        "capacity_ok": m["expected_review_load_with_audit"] <= c["capacity"] + 1e-12,
    }
    return {"metrics": m, **checks, "meets_constraints": fitted["feasible"] and all(checks.values())}


_OFFLINE_KEYS = {"gold", "expected", "expected_output", "label", "human_label", "is_error", "reference", "answer_key"}


def runtime_risk(signals, weights):
    """Weighted average of runtime signals in [0, 1]. Only configured signals are accepted."""
    if not weights:
        raise ValueError("weights are required")
    bad = set(weights) & _OFFLINE_KEYS
    if bad:
        raise ValueError(f"offline labels cannot be runtime signals: {sorted(bad)}")
    unknown = set(signals) - set(weights)
    if unknown:
        raise ValueError(f"unexpected runtime signals: {sorted(unknown)}")
    total = 0.0
    for k, w in weights.items():
        if not is_num(w) or w < 0:
            raise ValueError("signal weights must be >= 0")
        if k not in signals:
            # Missing runtime evidence is treated as maximum risk.
            v = 1.0
        else:
            v = signals[k]
            if not is_num(v) or not 0 <= v <= 1:
                raise ValueError(f"signal {k!r} must be in [0, 1]")
        total += w * v
    den = sum(weights.values())
    if den <= 0:
        raise ValueError("signal weights must sum to > 0")
    return total / den


def decide(fitted, case_id, risk, hard_rule, policy_version, seed=0):
    """Runtime routing decision. A stale policy fails safe by escalating everything."""
    if policy_version != fitted["policy_version"]:
        return {"action": "escalate", "reason": "stale_threshold_refit_required"}
    if hard_rule:
        return {"action": "escalate", "reason": "hard_rule"}
    if fitted.get("escalate_all"):
        return {"action": "escalate", "reason": "no_feasible_threshold"}
    if not is_num(risk):
        return {"action": "escalate", "reason": "missing_risk_score"}
    if risk >= fitted["threshold"]:
        return {"action": "escalate", "reason": "risk_threshold"}
    h = hashlib.sha256(f"{seed}:{policy_version}:{case_id}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2 ** 64
    if u < fitted["audit_rate"]:
        return {"action": "audit", "reason": "random_audit"}
    return {"action": "accept", "reason": "below_threshold"}
