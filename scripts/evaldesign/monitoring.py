"""Point-in-time exposure screening and delayed outcome scoring."""

from collections import defaultdict, deque
from datetime import date

LEVELS = {"confirmed": 4, "probable": 3, "plausible": 2, "speculative": 1}
ACTIONS = {
    "confirmed": "Notify analyst and check delivery schedules",
    "probable": "Request supplier inventory and continuity update",
    "plausible": "Watch and verify sourcing",
    "speculative": "Research the proposed link",
}


def screen(event, sites, links, max_hops=6):
    cutoff = date.fromisoformat(event["occurred"])
    if date.fromisoformat(event["reported"]) < cutoff:
        raise ValueError("report precedes incident")
    if not event.get("location") and not event.get("supplier"):
        raise ValueError("location or supplier required")
    severity, credibility = event["severity"], event["credibility"]
    if not (0 <= severity <= 1 and 0 <= credibility <= 1):
        raise ValueError("event inputs must be in [0,1]")

    def eligible(row):
        return (
            row.get("published")
            and date.fromisoformat(row["published"]) < cutoff
            and (not row.get("expires") or date.fromisoformat(row["expires"]) >= cutoff)
        )

    outgoing = defaultdict(list)
    for link in links:
        if eligible(link):
            outgoing[link["source"]].append(link)
    queue = deque()
    for site in sites:
        if eligible(site) and all(
            not event.get(key) or event[key].casefold() == site[key].casefold()
            for key in ("location", "supplier")
        ):
            queue.append(([site["facility"]], [site]))
    best = {}
    while queue:
        path, evidence = queue.popleft()
        if len(path) > max_hops:
            continue
        for link in outgoing[path[-1]]:
            if link.get("facility") and link["facility"] != path[0]:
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
            priority = credibility * severity * (0.5 + LEVELS[level] / 8) / (1 + 0.1 * (len(path) - 1))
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


def backtest(case, k=5):
    if k < 1:
        raise ValueError("k must be positive")
    event = case["event"]
    ranked = screen(event, case["sites"], case["links"])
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
