"""Point-in-time exposure screening and delayed outcome scoring."""

import random
import statistics
from collections import defaultdict, deque
from datetime import date

LEVELS = {"confirmed": 4, "probable": 3, "plausible": 2, "speculative": 1}
ACTIONS = {
    "confirmed": "Notify analyst and check delivery schedules",
    "probable": "Request supplier inventory and continuity update",
    "plausible": "Watch and verify sourcing",
    "speculative": "Research the proposed link",
}


def _matches(site, event, key):
    needle = event.get(key)
    if not needle:
        return True
    folded = needle.casefold()
    candidates = [site.get(key), *(site.get(f"{key}_aliases") or ())]
    return any(isinstance(value, str) and value.casefold() == folded for value in candidates)


def _mean(values):
    items = list(values)
    return sum(items) / len(items) if items else None


def _percentile(values, q):
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _cluster_bootstrap(pairs, confidence=0.95, n_bootstrap=2000, seed=0):
    clusters = defaultdict(list)
    for group_id, delta in pairs:
        clusters[str(group_id)].append(delta)
    if len(clusters) < 2:
        return None
    sums = [(sum(vals), len(vals)) for _, vals in sorted(clusters.items())]
    total_n = sum(n for _, n in sums)
    delta = sum(s for s, _ in sums) / total_n
    rng = random.Random(seed)
    k = len(sums)
    boots = []
    for _ in range(n_bootstrap):
        s = n = 0
        for _ in range(k):
            cs, cn = sums[rng.randrange(k)]
            s += cs
            n += cn
        boots.append(s / n)
    alpha = (1 - confidence) / 2
    return {
        "delta": delta,
        "ci": [_percentile(boots, alpha), _percentile(boots, 1 - alpha)],
        "confidence": confidence,
        "n_groups": k,
    }


def _recall_at_k(ranked, case, k):
    positives = {name for name, row in case["outcomes"].items() if row["affected"] is True}
    if not positives:
        return None, 0, 0
    alerts = [r["target"] for r in ranked if r["kind"] == case["target_kind"]][:k]
    hits = len(positives & set(alerts))
    return hits / len(positives), hits, len(positives)


def screen(event, sites, links, max_hops=6, min_level="speculative", hop_penalty=0.1):
    if not 0 <= hop_penalty <= 1:
        raise ValueError("hop penalty outside [0, 1]")
    if min_level not in LEVELS:
        raise ValueError(f"unknown level: {min_level!r}")
    min_rank = LEVELS[min_level]
    cutoff = date.fromisoformat(event["occurred"])
    if date.fromisoformat(event["reported"]) < cutoff:
        raise ValueError("report precedes incident")
    if not event.get("location") and not event.get("supplier"):
        raise ValueError("location or supplier required")
    severity, credibility = event["severity"], event["credibility"]
    if not (0 <= severity <= 1 and 0 <= credibility <= 1):
        raise ValueError("event inputs must be in [0,1]")

    def eligible(row):
        if not (
            row.get("published")
            and date.fromisoformat(row["published"]) < cutoff
            and (not row.get("expires") or date.fromisoformat(row["expires"]) >= cutoff)
        ):
            return False
        level = row["level"]
        if level not in LEVELS:
            raise ValueError(f"unknown level: {level!r}")
        return LEVELS[level] >= min_rank

    outgoing = defaultdict(list)
    for link in links:
        if eligible(link):
            outgoing[link["source"]].append(link)
    queue = deque()
    for site in sites:
        if eligible(site) and all(_matches(site, event, key) for key in ("location", "supplier")):
            queue.append(([site["facility"]], [site]))
    best = {}
    while queue:
        path, evidence = queue.popleft()
        if len(path) > max_hops:
            continue
        for link in outgoing[path[-1]]:
            if link.get("facility") and link["facility"] not in path:
                continue
            target = link["target"]
            if target in path:
                continue
            route = path + [target]
            records = evidence + [link]
            queue.append((route, records))
            if link["kind"] not in {"supplier", "oem"}:
                continue
            level = min((r["level"] for r in records), key=LEVELS.get)
            priority = (
                credibility * severity * (0.5 + LEVELS[level] / 8) / (1 + hop_penalty * (len(path) - 1))
            )
            if target not in best or best[target]["priority"] < priority:
                best[target] = {
                    "target": target,
                    "kind": link["kind"],
                    "path": route,
                    "evidence": records,
                    "level": level,
                    "priority": priority,
                    "action": ACTIONS[level],
                }
                if "exposure_probability" in link:
                    probability = link["exposure_probability"]
                    if not 0 <= probability <= 1:
                        raise ValueError("invalid exposure probability")
                    best[target]["probability"] = probability
    return sorted(best.values(), key=lambda row: (-row["priority"], row["target"]))


def backtest(case, k=5, min_level="speculative", hop_penalty=0.1):
    if k < 1:
        raise ValueError("k must be positive")
    event = case["event"]
    ranked = screen(event, case["sites"], case["links"], min_level=min_level, hop_penalty=hop_penalty)
    # Only now open the outcome labels. One queue per target class.
    alerts = [r for r in ranked if r["kind"] == case["target_kind"]][:k]
    labels = case["outcomes"]
    positives = {name for name, row in labels.items() if row["affected"] is True}
    hits = positives & {r["target"] for r in alerts}
    reviews = [labels[r["target"]] for r in alerts if r["target"] in labels]
    yields = [r["actionable"] for r in reviews if isinstance(r.get("actionable"), bool)]
    reported = date.fromisoformat(event["reported"])
    probabilities = [
        (r["probability"], labels[r["target"]]["affected"])
        for r in alerts
        if "probability" in r and isinstance(labels.get(r["target"], {}).get("affected"), bool)
    ]
    return {
        "event": event,
        "ranked": ranked,
        "k": k,
        "alerts": [r["target"] for r in alerts],
        "recall_at_k": len(hits) / len(positives) if positives else None,
        "lead_days": {
            name: (date.fromisoformat(labels[name]["disclosed"]) - reported).days for name in sorted(hits)
        },
        "false_alerts": sum(r["affected"] is False for r in reviews),
        "unresolved": len(alerts) - sum(isinstance(r.get("affected"), bool) for r in reviews),
        "investigation_yield": sum(yields) / len(yields) if yields else None,
        "traceability": (
            sum(all(e.get("url") for e in r["evidence"]) for r in alerts) / len(alerts) if alerts else None
        ),
        "depths_reached": sorted({len(r["path"]) - 1 for r in ranked}),
        "brier": (
            sum((p - y) ** 2 for p, y in probabilities) / len(probabilities) if probabilities else None
        ),
    }


def backtest_suite(
    cases,
    k=5,
    ks=(1, 3, 5),
    min_level="speculative",
    compare_confirmed_only=True,
    seed=0,
):
    if k < 1:
        raise ValueError("k must be positive")
    if min_level not in LEVELS:
        raise ValueError(f"unknown level: {min_level!r}")
    curve_ks = sorted({*ks, k})
    if any(ki < 1 for ki in curve_ks):
        raise ValueError("all ks must be positive")
    items = cases["cases"] if isinstance(cases, dict) and "cases" in cases else cases
    if not items:
        raise ValueError("cases must not be empty")
    seen_ids = set()
    for case in items:
        cid = case.get("case_id")
        if not cid:
            raise ValueError("each case requires case_id")
        if cid in seen_ids:
            raise ValueError(f"duplicate case_id: {cid!r}")
        seen_ids.add(cid)

    groups = {str(case.get("group_id") or case["case_id"]) for case in items}
    results = []
    summaries = []
    total_alerts = 0
    total_hits = 0
    total_positives = 0
    total_false_alerts = 0
    total_unresolved = 0
    all_lead_days = []
    squared_errors = []
    depths = []
    curve_values = defaultdict(list)

    for case in items:
        res = backtest(case, k=k, min_level=min_level)
        results.append((case, res))
        cid = case["case_id"]
        gid = str(case.get("group_id") or cid)
        summaries.append(
            {
                "case_id": cid,
                "group_id": gid,
                "alerts": res["alerts"],
                "recall_at_k": res["recall_at_k"],
                "false_alerts": res["false_alerts"],
                "unresolved": res["unresolved"],
                "lead_days": res["lead_days"],
                "brier": res["brier"],
                "traceability": res["traceability"],
                "depths_reached": res["depths_reached"],
            }
        )
        total_alerts += len(res["alerts"])
        _, hits_n, pos_n = _recall_at_k(res["ranked"], case, k)
        total_hits += hits_n
        total_positives += pos_n
        total_false_alerts += res["false_alerts"]
        total_unresolved += res["unresolved"]
        all_lead_days.extend(res["lead_days"].values())
        depths.extend(res["depths_reached"])
        labels = case["outcomes"]
        alerted = [r for r in res["ranked"] if r["kind"] == case["target_kind"]][:k]
        for row in alerted:
            if "probability" in row and isinstance(labels.get(row["target"], {}).get("affected"), bool):
                squared_errors.append((row["probability"] - labels[row["target"]]["affected"]) ** 2)
        for ki in curve_ks:
            rec_i, _, _ = _recall_at_k(res["ranked"], case, ki)
            if rec_i is not None:
                curve_values[ki].append(rec_i)

    recalls = [res["recall_at_k"] for _, res in results if res["recall_at_k"] is not None]
    recall_at_k = _mean(recalls)
    traceabilities = [res["traceability"] for _, res in results if res["traceability"] is not None]
    yields = [res["investigation_yield"] for _, res in results if res["investigation_yield"] is not None]

    loc_recalls = []
    for case in items:
        if case["event"].get("location"):
            loc_event = {key: value for key, value in case["event"].items() if key != "supplier"}
            loc_case = {**case, "event": loc_event}
            loc_res = backtest(loc_case, k=k, min_level=min_level)
            if loc_res["recall_at_k"] is not None:
                loc_recalls.append(loc_res["recall_at_k"])

    report = {
        "n_incidents": len(items),
        "n_groups": len(groups),
        "promotion_eligible": len(groups) >= 2,
        "k": k,
        "min_level": min_level,
        "recall_at_k": recall_at_k,
        "micro_recall_at_k": total_hits / total_positives if total_positives else None,
        "recall_curve": {str(ki): _mean(curve_values[ki]) for ki in curve_ks},
        "total_alerts": total_alerts,
        "total_hits": total_hits,
        "total_positives": total_positives,
        "total_false_alerts": total_false_alerts,
        "false_alert_rate": total_false_alerts / total_alerts if total_alerts else None,
        "total_unresolved": total_unresolved,
        "unresolved_rate": total_unresolved / total_alerts if total_alerts else None,
        "lead_days": {
            "count": len(all_lead_days),
            "mean": _mean(all_lead_days),
            "median": statistics.median(all_lead_days) if all_lead_days else None,
            "min": min(all_lead_days) if all_lead_days else None,
            "max": max(all_lead_days) if all_lead_days else None,
        },
        "mean_traceability": _mean(traceabilities),
        "mean_investigation_yield": _mean(yields),
        "brier": _mean(squared_errors),
        "max_depth_reached": max(depths) if depths else None,
        "location_only_recall_at_k": _mean(loc_recalls),
        "cases": summaries,
    }

    if compare_confirmed_only and min_level != "confirmed":
        conf_recalls = []
        conf_false_alerts = 0
        recovered = []
        delta_pairs = []
        for case, res in results:
            conf_res = backtest(case, k=k, min_level="confirmed")
            conf_false_alerts += conf_res["false_alerts"]
            if conf_res["recall_at_k"] is not None:
                conf_recalls.append(conf_res["recall_at_k"])
            if res["recall_at_k"] is not None and conf_res["recall_at_k"] is not None:
                diff = res["recall_at_k"] - conf_res["recall_at_k"]
                gid = str(case.get("group_id") or case["case_id"])
                delta_pairs.append((gid, diff))
                if diff > 1e-12:
                    recovered.append(case["case_id"])
        conf_mean = _mean(conf_recalls)
        report["ablation_vs_confirmed_only"] = {
            "confirmed_only_recall_at_k": conf_mean,
            "all_levels_recall_at_k": recall_at_k,
            "recall_delta": (
                recall_at_k - conf_mean if recall_at_k is not None and conf_mean is not None else None
            ),
            "confirmed_only_false_alerts": conf_false_alerts,
            "all_levels_false_alerts": total_false_alerts,
            "false_alert_delta": total_false_alerts - conf_false_alerts,
            "recovered_incidents": sorted(recovered),
            "paired_bootstrap": _cluster_bootstrap(delta_pairs, seed=seed),
        }

    return report
