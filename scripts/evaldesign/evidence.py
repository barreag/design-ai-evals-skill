"""Offline evidence audit v1. Verification is a recorded attestation."""

from urllib.parse import urlsplit


def ratio(count, total):
    return count / total if total else None


def qualifies(source, retrieved):
    url = urlsplit(source.get("url") or "")
    return (
        source["source_id"] in retrieved
        and source.get("stance") == "supports"
        and source.get("entailed") is not False
        and source.get("verified") is True
        and source.get("illustrative") is False
        and url.scheme in {"https", "http"}
        and bool(url.hostname)
        and bool((source.get("excerpt") or "").strip())
    )


def audit(run):
    tasks = set(run["tasks"])
    docs = run["documents"]
    hits = {d["task_id"] for d in docs if d["source_id"]}
    retrieved = {d["source_id"] for d in docs if d["source_id"]}
    claims = []
    used = set()
    publishers = set()
    for claim in run["claims"]:
        sources = claim["evidence"]
        support = [s for s in sources if qualifies(s, retrieved)]
        conflicts = [s["source_id"] for s in sources if s.get("stance") == "contradicts"]
        origins = {(s.get("publisher") or "").strip().casefold() for s in support} - {""}
        reasons = []
        if claim["inferred"]:
            reasons.append("inferred")
        if not support:
            reasons.append("no qualifying citation")
        if conflicts:
            reasons.append("contradictory evidence")
        if claim.get("valid_at") is None:
            reasons.append("temporal scope unknown")
        if any(not s.get("published") for s in support):
            reasons.append("publication date missing")
        backed = bool(support) and not conflicts and not claim["inferred"]
        ids = sorted({s["source_id"] for s in support})
        if backed:
            used.update(ids)
            publishers.update(origins)
        claims.append(
            dict(
                claim,
                backed=backed,
                qualifying_ids=ids,
                conflicts=conflicts,
                publisher_count=len(origins),
                review=reasons,
            )
        )
    asserted = [c for c in claims if not c["inferred"]]
    backed_count = sum(c["backed"] for c in asserted)
    labels = [
        s["entailed"]
        for c in asserted
        for s in c["evidence"]
        if s.get("stance") == "supports" and isinstance(s.get("entailed"), bool)
    ]
    cost = run.get("cost")
    return {
        "grader": "evidence-v1",
        "asserted": len(asserted),
        "inferred": len(claims) - len(asserted),
        "backed": backed_count,
        "evidence_backed_rate": ratio(backed_count, len(asserted)),
        "unsupported_assertion_rate": ratio(len(asserted) - backed_count, len(asserted)),
        "reviewed_support_citations": len(labels),
        "reviewed_entailment_rate": ratio(sum(labels), len(labels)),
        "undated_claims": sum(not any(s.get("published") for s in c["evidence"]) for c in asserted),
        "unknown_temporal_scope": sum(c.get("valid_at") is None for c in asserted),
        "tasks": len(tasks),
        "task_hit_rate": ratio(len(tasks & hits), len(tasks)),
        "unanswered_tasks": sorted(tasks - hits),
        "unique_sources": len(retrieved),
        "source_use_rate": ratio(len(used), len(retrieved)),
        "distinct_publishers": len(publishers),
        "multi_publisher_claims": sum(c["backed"] and c["publisher_count"] >= 2 for c in asserted),
        "tasks_per_backed_claim": ratio(len(tasks), backed_count) if tasks else None,
        "cost_per_backed_claim": ratio(cost, backed_count) if cost is not None else None,
        "claims": claims,
    }
