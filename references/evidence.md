# Evidence audit v1

Run `python3 scripts/cli.py evidence --run run.json`. Minimal input follows.

```json
{
  "tasks": {"t": "Check the supplier disclosure"},
  "documents": [{"task_id": "t", "source_id": "filing"}],
  "claims": [{
    "source": "A", "relation": "supplies", "target": "B", "inferred": false,
    "evidence": [{"source_id": "filing", "url": "https://example.org/filing",
      "excerpt": "A supplies B", "verified": true, "illustrative": false,
      "stance": "supports", "publisher": "A", "published": "2025-02-01"}]
  }]
}
```

Use one record per distinct claim and stable document IDs. Retain confidence, reasoning, explicit validity date (valid_at), source type and contradiction records (stance contradicts). Each assertion needs a retrieved, verified, nonillustrative supporting citation with a web URL and excerpt. Any conflict blocks credit. Inferred claims stay in the review queue outside the denominator. Missing dates trigger review. Empty denominators yield null.

Verification is supplied by the collector. On a sample, compare the excerpt to the original, check entity identity, direction, scope and date, and annotate each supporting citation with boolean entailed. False disqualifies that citation. Report reviewed entailment separately. Investigate common upstream sources before treating publishers as independent.

Compare fixed task plans. Task hit rate measures tasks returning a document or link. Source use measures unique retrieved IDs cited by backed claims divided by unique retrieved IDs. Inspect unanswered tasks and missing subquestions separately. Supply optional total cost in consistent units. Track tasks per backed claim when spend is unavailable. Reject apparent gains achieved by dropping difficult tasks or reducing supported discoveries.
