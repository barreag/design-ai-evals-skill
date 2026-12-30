"""Group-aware splits and constrained hill climbing."""
import copy
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

from .common import digest, is_num, percentile

LAYERS = ("structure", "inputs", "instructions", "model")


def group_split(records, group_key="group_id", fractions=(0.4, 0.4, 0.2), seed=0,
                names=("dev", "selection", "test"), id_key="case_id"):
    """Split whole groups. Fractions are approximate because groups are indivisible."""
    if len(fractions) != len(names) or any(f <= 0 for f in fractions) or abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must be positive, match names, and sum to 1")
    if len(set(names)) != len(names):
        raise ValueError("split names must be unique")
    groups = defaultdict(list)
    seen = set()
    for r in records:
        if r.get(group_key) in (None, ""):
            raise ValueError(f"record missing group key {group_key!r}")
        if id_key:
            rid = r.get(id_key)
            if rid in (None, ""):
                raise ValueError(f"record missing {id_key!r}")
            if rid in seen:
                raise ValueError(f"duplicate {id_key} {rid!r}")
            seen.add(rid)
        groups[str(r[group_key])].append(r)
    if len(groups) < len(names):
        raise ValueError(f"need at least {len(names)} groups, got {len(groups)}")
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    total = len(records)
    out = {n: [] for n in names}
    # Seed each split with one group, then assign each remaining group to the
    # split with the largest relative deficit.
    for i, n in enumerate(names):
        out[n].extend(groups[keys[i]])
    for k in keys[len(names):]:
        n = max(names, key=lambda x: fractions[names.index(x)] * total - len(out[x]))
        out[n].extend(groups[k])
    return out


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def paired_bootstrap(baseline, candidate, confidence=0.95, n_bootstrap=2000, seed=0, metric="outcome"):
    """Paired cluster bootstrap. baseline/candidate map case_id -> result dict."""
    if set(baseline) != set(candidate):
        raise ValueError("paired comparison requires the same case ids")
    if not baseline:
        raise ValueError("no cases to compare")
    clusters = defaultdict(list)
    for cid in baseline:
        a, b = baseline[cid], candidate[cid]
        ga, gb = a.get("group_id", cid), b.get("group_id", cid)
        if ga != gb:
            raise ValueError(f"group mismatch for case {cid!r}")
        clusters[str(ga)].append(b[metric] - a[metric])
    sums = [(sum(v), len(v)) for _, v in sorted(clusters.items())]
    delta = sum(s for s, _ in sums) / sum(n for _, n in sums)
    rng = random.Random(seed)
    k = len(sums)
    boots = []
    for _ in range(n_bootstrap):
        s = n = 0
        for _ in range(k):
            a, b = sums[rng.randrange(k)]
            s += a
            n += b
        boots.append(s / n)
    alpha = (1 - confidence) / 2
    return {
        "delta": delta,
        "ci": [percentile(boots, alpha), percentile(boots, 1 - alpha)],
        "confidence": confidence,
        "n_cases": len(baseline),
        "n_groups": k,
    }


def guardrail_violations(guards, candidate, baseline=None):
    """Check absolute limits and, if baseline is given, regressions."""
    out = []
    for g in guards:
        gid = g["guardrail_id"]
        c = _mean(r["guardrails"][gid] for r in candidate.values())
        higher = g["direction"] == "higher"
        if (higher and c < g["limit"] - 1e-12) or (not higher and c > g["limit"] + 1e-12):
            out.append({"guardrail_id": gid, "type": "limit", "value": c, "limit": g["limit"]})
        if baseline is not None:
            b = _mean(r["guardrails"][gid] for r in baseline.values())
            worse = (b - c) if higher else (c - b)
            if worse > g.get("max_regression", 0.0) + 1e-12:
                out.append({"guardrail_id": gid, "type": "regression", "value": c, "baseline": b})
    return out


def pareto_front(points, quality="quality", cost="cost"):
    """Non-dominated points: higher quality and lower cost are better."""
    pts = list(points)
    front = []
    for i, p in enumerate(pts):
        dominated = False
        for j, q in enumerate(pts):
            if i == j:
                continue
            if q[quality] >= p[quality] and q[cost] <= p[cost] and (
                q[quality] > p[quality] or q[cost] < p[cost]
            ):
                dominated = True
                break
        if not dominated:
            front.append(p)
    return sorted(front, key=lambda p: (p[cost], -p[quality]))


def flipped_cases(baseline, candidate):
    out = {"improved": [], "regressed": []}
    for cid in baseline:
        d = candidate[cid]["outcome"] - baseline[cid]["outcome"]
        if abs(d) > 1e-12:
            key = "improved" if d > 0 else "regressed"
            out[key].append({
                "case_id": cid,
                "baseline_trace_id": baseline[cid].get("trace_id"),
                "candidate_trace_id": candidate[cid].get("trace_id"),
                "before": baseline[cid]["outcome"],
                "after": candidate[cid]["outcome"],
                "delta": d,
            })
    return out


class _BudgetExceeded(Exception):
    pass


class HillClimber:
    """Search over harness candidates with frozen layers and a frozen grader.

    Candidate format: {"structure": ..., "inputs": ..., "instructions": ..., "model": ...}
    evaluator(candidate, case, eval_run_id) -> {"outcome": number, "guardrails": {...},
        "tokens": number, "cost": number, "feedback"?: str, "trace"?: any}
    proposer(context) -> candidate | {"candidate": candidate, "tokens": n, "cost": x} | None
    """

    def __init__(self, splits, evaluator, guardrails, history_path, eval_run_id,
                 max_tokens=None, max_cost=None, screen_size=6, screen_min_delta=0.0,
                 early_stop_delta=-0.1, early_stop_min_cases=3, patience=3,
                 confidence=0.95, n_bootstrap=1000, seed=0, audit=None,
                 grader_fingerprint=None, min_delta=0.0):
        if max_tokens is None and max_cost is None:
            raise ValueError("set max_tokens and/or max_cost")
        self._splits = copy.deepcopy(splits)
        self._check_splits()
        self.evaluator = evaluator
        self.guardrails = copy.deepcopy(list(guardrails))
        self.history_path = Path(history_path)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        if self.history_path.exists():
            raise FileExistsError(f"{self.history_path} exists; use a new path for each eval run")
        self.eval_run_id = eval_run_id
        self.max_tokens = max_tokens
        self.max_cost = max_cost
        if screen_size < 1:
            raise ValueError("screen_size must be >= 1")
        self.screen_size = screen_size
        self.screen_min_delta = screen_min_delta
        self.early_stop_delta = early_stop_delta
        self.early_stop_min_cases = early_stop_min_cases
        self.patience = patience
        self.confidence = confidence
        self.n_bootstrap = n_bootstrap
        self.seed = seed
        self.audit = audit
        self.grader_fingerprint = grader_fingerprint
        self.min_delta = min_delta
        self.tokens = 0.0
        self.cost = 0.0
        self._step_tokens = 0.0
        self._step_cost = 0.0
        self.archive = []
        self.incumbent = None
        self._inc_sel = None
        self._inc_dev = None
        self._baseline = None
        self._last_selection = None
        self._frozen_guards = digest(self.guardrails)
        self._initial_fingerprint = grader_fingerprint() if grader_fingerprint else None
        # Fixed screening subset: prefer distinct groups.
        sel = list(self._splits["selection"])
        random.Random(seed).shuffle(sel)
        first, rest, seen = [], [], set()
        for c in sel:
            g = str(c.get("group_id", c["case_id"]))
            (rest if g in seen else first).append(c)
            seen.add(g)
        self._screen = (first + rest)[:screen_size]
        self._log({"event": "start", "splits": {k: len(v) for k, v in self._splits.items()},
                   "grader_fingerprint": self._initial_fingerprint})

    def _check_splits(self):
        s = self._splits
        for n in ("dev", "selection", "test"):
            if not s.get(n):
                raise ValueError(f"split {n!r} is empty or missing")
        ids, groups = {}, {}
        for n in ("dev", "selection", "test"):
            for c in s[n]:
                cid = c.get("case_id")
                if cid in (None, ""):
                    raise ValueError("case missing case_id")
                if c.get("group_id") in (None, ""):
                    raise ValueError(f"case {cid!r} missing group_id")
                if cid in ids:
                    raise ValueError(f"duplicate case_id {cid!r}")
                ids[cid] = n
                g = str(c["group_id"])
                if g in groups and groups[g] != n:
                    raise ValueError(f"group {g!r} leaks across {groups[g]} and {n}")
                groups[g] = n

    def _log(self, row):
        row = {"eval_run_id": self.eval_run_id, **row}
        with open(self.history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _integrity(self):
        if digest(self.guardrails) != self._frozen_guards:
            raise RuntimeError("guardrails changed during search")
        if self.grader_fingerprint and self.grader_fingerprint() != self._initial_fingerprint:
            raise RuntimeError("grader changed during search")

    def _exhausted(self):
        return ((self.max_tokens is not None and self.tokens >= self.max_tokens)
                or (self.max_cost is not None and self.cost >= self.max_cost))

    def _charge(self, tokens, cost, required=True):
        vals = {}
        for name, v, limit in (("tokens", tokens, self.max_tokens), ("cost", cost, self.max_cost)):
            if v is None:
                if required and limit is not None:
                    raise ValueError(f"{name} is budgeted but the call did not report it")
                v = 0
            if not is_num(v) or v < 0:
                raise ValueError(f"invalid {name}: {v!r}")
            vals[name] = float(v)
        self.tokens += vals["tokens"]
        self.cost += vals["cost"]
        self._step_tokens += vals["tokens"]
        self._step_cost += vals["cost"]

    def _eval_case(self, candidate, case, final=False):
        self._integrity()
        if not final and self._exhausted():
            raise _BudgetExceeded()
        r = copy.deepcopy(self.evaluator(copy.deepcopy(candidate), copy.deepcopy(case), self.eval_run_id))
        self._integrity()
        if not isinstance(r, dict):
            raise ValueError("evaluator must return a dict")
        if r.get("scope") == "module":
            raise ValueError("hill climbing needs end-to-end results, not isolated module results")
        outcome = r.get("outcome", r.get("reward"))
        if not is_num(outcome):
            raise ValueError("evaluator result needs a numeric outcome")
        r["outcome"] = float(outcome)
        r["group_id"] = case["group_id"]
        r.setdefault("guardrails", {})
        for g in self.guardrails:
            v = r["guardrails"].get(g["guardrail_id"])
            if not is_num(v):
                raise ValueError(f"missing or invalid guardrail {g['guardrail_id']!r}")
        if final:
            return r
        self._charge(r.get("tokens"), r.get("cost"))
        return r

    def _eval_all(self, candidate, cases, final=False, existing=None):
        out = dict(existing or {})
        for c in cases:
            if c["case_id"] not in out:
                out[c["case_id"]] = self._eval_case(candidate, c, final=final)
        return {c["case_id"]: out[c["case_id"]] for c in cases}

    def _aggregate(self, results):
        return {
            "outcome": _mean(r["outcome"] for r in results.values()),
            "cost_per_case": _mean(r.get("cost", 0) or 0 for r in results.values()),
            "tokens_per_case": _mean(r.get("tokens", 0) or 0 for r in results.values()),
            "guardrails": {g["guardrail_id"]: _mean(r["guardrails"][g["guardrail_id"]] for r in results.values())
                           for g in self.guardrails},
        }

    @staticmethod
    def _validate_candidate(c):
        if not isinstance(c, dict):
            raise ValueError("candidate must be a dict keyed by layer")
        bad = set(c) - set(LAYERS)
        if bad:
            raise ValueError(f"candidate contains non-editable or unknown layers: {sorted(bad)}")

    def _archive_add(self, cid, candidate, results, status):
        a = self._aggregate(results)
        self.archive.append({
            "candidate_id": cid,
            "candidate": copy.deepcopy(candidate),
            "quality": a["outcome"],
            "cost": a["cost_per_case"] if any(r.get("cost") for r in results.values()) else a["tokens_per_case"],
            "status": status,
            "guardrails_ok": not guardrail_violations(self.guardrails, results),
        })

    def _decision(self, base, cand):
        comp = paired_bootstrap(base, cand, self.confidence, self.n_bootstrap, self.seed)
        viol = guardrail_violations(self.guardrails, cand, base)
        reasons = []
        if comp["n_groups"] < 2:
            reasons.append("insufficient independent groups for promotion")
        if comp["delta"] <= self.min_delta or comp["ci"][0] <= 0:
            reasons.append("outcome gain does not beat noise or minimum delta")
        if viol:
            reasons.append("guardrail violation")
        return {**comp, "accepted": not reasons, "reasons": reasons, "guardrail_violations": viol}

    def run(self, initial, proposer, rounds):
        if self.incumbent is not None:
            raise RuntimeError("this HillClimber has already run")
        self._validate_candidate(initial)
        for rd in rounds:
            if rd.get("layer") not in LAYERS:
                raise ValueError(f"round layer must be one of {LAYERS}")
            if not rd.get("target_failure"):
                raise ValueError("each round must name a target_failure")
        self._baseline = copy.deepcopy(initial)
        self.incumbent = copy.deepcopy(initial)
        stop = "completed"
        try:
            self._inc_sel = self._eval_all(self.incumbent, self._splits["selection"])
            self._inc_dev = self._eval_all(self.incumbent, self._splits["dev"])
            self._archive_add("c0", self.incumbent, self._inc_sel, "baseline")
            n = 0
            for ri, rd in enumerate(rounds):
                layer = rd["layer"]
                stale = 0
                for _ in range(int(rd.get("iterations", 5))):
                    if self._exhausted():
                        raise _BudgetExceeded()
                    if stale >= self.patience:
                        self._log({"event": "patience_stop", "round": ri, "layer": layer,
                                   "target_failure": rd["target_failure"]})
                        break
                    n += 1
                    cid = f"c{n}"
                    self._step_tokens = self._step_cost = 0.0
                    base_log = {"event": "candidate", "round": ri, "candidate_id": cid,
                                "layer": layer, "target_failure": rd["target_failure"]}
                    try:
                        status = self._iterate(proposer, rd, n, cid, base_log)
                    except _BudgetExceeded:
                        self._log({**base_log, "status": "budget_exhausted", **self._gains(None)})
                        raise
                    stale = 0 if status == "accepted" else stale + 1
        except _BudgetExceeded:
            stop = "budget_exhausted"
        if self._inc_sel is None:
            self._log({"event": "stop", "reason": stop})
            raise RuntimeError("budget exhausted before the baseline could be evaluated")
        summary = {
            "eval_run_id": self.eval_run_id,
            "stop_reason": stop,
            "best_candidate": copy.deepcopy(self.incumbent),
            "selection": self._aggregate(self._inc_sel),
            "tokens": self.tokens,
            "cost": self.cost,
            "pareto": pareto_front([a for a in self.archive if a["guardrails_ok"]]),
            "archive": copy.deepcopy(self.archive),
        }
        self._log({"event": "stop", "reason": stop, "tokens": self.tokens, "cost": self.cost})
        return summary

    def _gains(self, delta):
        return {
            "delta": delta,
            "tokens": self._step_tokens,
            "cost": self._step_cost,
            "gain_per_1k_tokens": (delta / self._step_tokens * 1000) if delta is not None and self._step_tokens else None,
            "gain_per_cost": (delta / self._step_cost) if delta is not None and self._step_cost else None,
        }

    def _iterate(self, proposer, rd, n, cid, base_log):
        layer = rd["layer"]
        dev_view = []
        cases = {c["case_id"]: c for c in self._splits["dev"]}
        for case_id, r in self._inc_dev.items():
            dev_view.append({"case": copy.deepcopy(cases[case_id]), "result": copy.deepcopy(r)})
        context = {
            "iteration": n,
            "layer": layer,
            "target_failure": rd["target_failure"],
            "incumbent": copy.deepcopy(self.incumbent),
            "dev": dev_view,
            "selection": copy.deepcopy(self._last_selection or self._aggregate(self._inc_sel)),
            "archive": [
                {"candidate_id": a["candidate_id"], "candidate": copy.deepcopy(a["candidate"]),
                 "quality": a["quality"], "cost": a["cost"], "status": a["status"]}
                for a in self.archive
            ],
        }
        proposal = proposer(context)
        if proposal is None:
            self._log({**base_log, "status": "no_proposal", **self._gains(None)})
            return "no_proposal"
        if isinstance(proposal, dict) and "candidate" in proposal and set(proposal) <= {"candidate", "tokens", "cost"}:
            self._charge(proposal.get("tokens"), proposal.get("cost"))
            candidate = proposal["candidate"]
        else:
            candidate = proposal

        def reject(status, **kw):
            delta = kw.pop("delta", None)
            self._log({**base_log, "status": status, **kw, **self._gains(delta)})
            return status

        try:
            self._validate_candidate(candidate)
        except ValueError as e:
            return reject("rejected_out_of_scope", reason=str(e))
        candidate = copy.deepcopy(candidate)
        missing = object()
        keys = set(candidate) | set(self.incumbent)
        changed = sorted(k for k in keys if candidate.get(k, missing) != self.incumbent.get(k, missing))
        if not changed:
            return reject("rejected_no_change")
        outside = [k for k in changed if k != layer]
        if outside:
            return reject("rejected_out_of_scope", reason=f"round may edit only {layer}; changed {outside}")
        if any(a["candidate"] == candidate for a in self.archive):
            return reject("rejected_duplicate")

        # Screen on a small fixed subset, stopping early if clearly worse.
        screen = {}
        for i, c in enumerate(self._screen, 1):
            screen[c["case_id"]] = self._eval_case(candidate, c)
            d = _mean(screen[k]["outcome"] - self._inc_sel[k]["outcome"] for k in screen)
            if i >= self.early_stop_min_cases and i < len(self._screen) and d <= self.early_stop_delta:
                return reject("early_stopped", delta=d, screened_cases=i)
        d = _mean(screen[k]["outcome"] - self._inc_sel[k]["outcome"] for k in screen)
        if d < self.screen_min_delta or (d == 0 and self.screen_min_delta >= 0):
            return reject("screen_rejected", delta=d, screened_cases=len(screen))

        full = self._eval_all(candidate, self._splits["selection"], existing=screen)
        dec = self._decision(self._inc_sel, full)
        self._integrity()
        flips = flipped_cases(self._inc_sel, full)
        if self.audit is not None:
            # Human audit hook. Its contents are not passed to the proposer.
            self.audit({"candidate_id": cid, "layer": layer, "decision": copy.deepcopy(dec),
                        **copy.deepcopy(flips)})
        status = "accepted" if dec["accepted"] else "rejected"
        self._last_selection = {
            "candidate_outcome": self._aggregate(full)["outcome"],
            "delta": dec["delta"],
            "ci": dec["ci"],
            "accepted": dec["accepted"],
            "reasons": dec["reasons"],
        }
        if dec["accepted"]:
            # Refresh dev traces for the proposer before committing the promotion,
            # so an interrupted round cannot leave inconsistent state.
            new_dev = self._eval_all(candidate, self._splits["dev"])
            self.incumbent = copy.deepcopy(candidate)
            self._inc_sel = full
            self._inc_dev = new_dev
            self._archive_add(cid, candidate, full, "accepted")
        else:
            best = self._aggregate(self._inc_sel)["outcome"]
            agg = self._aggregate(full)
            cheaper = agg["cost_per_case"] < self._aggregate(self._inc_sel)["cost_per_case"] or (
                agg["tokens_per_case"] < self._aggregate(self._inc_sel)["tokens_per_case"])
            if not dec["guardrail_violations"] and (agg["outcome"] >= best - 0.05 or cheaper):
                self._archive_add(cid, candidate, full, "archived")
        self._log({**base_log, "status": status, "ci": dec["ci"], "reasons": dec["reasons"],
                   "guardrail_violations": dec["guardrail_violations"],
                   "improved_cases": len(flips["improved"]), "regressed_cases": len(flips["regressed"]),
                   **self._gains(dec["delta"])})
        return status

    def blind_test(self):
        """Evaluate the original baseline and final candidate once. Returns aggregates only."""
        if self._inc_sel is None:
            raise RuntimeError("run the search before the blind test")
        self._integrity()
        marker = self.history_path.with_suffix(self.history_path.suffix + ".blind-test")
        try:
            fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            raise RuntimeError("blind test already used") from None
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps({"eval_run_id": self.eval_run_id, "candidate": digest(self.incumbent)}))
        test = self._splits["test"]
        base = self._eval_all(self._baseline, test, final=True)
        final = self._eval_all(self.incumbent, test, final=True)
        dec = self._decision(base, final)
        out = {"baseline": self._aggregate(base), "final": self._aggregate(final), "comparison": dec}
        self._log({"event": "blind_test", **out})
        return out
