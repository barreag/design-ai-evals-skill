# Cross-Agent Regression Case Studies

Two self-contained, offline case studies showing how **`design-ai-evals`** catches regressions, diagnoses root causes, enforces guardrails, and promotes measurable improvements on a one-time blind test across two different AI agents:

1. **Fundep Proposal Evaluator** — hard eligibility gates, evidence records, and human-review escalation for grant proposals.
2. **Supply-Chain Disruption Monitor** — citation/evidence auditing, confirmed-only ablation, and fixed-budget multi-tier ranking.

Both scripts use only the Python standard library and `evaldesign` (no external repositories or API keys required). Checked-in results ([`fundep_results.json`](fundep_results.json), [`supply_chain_results.json`](supply_chain_results.json)) are verified against fresh runs by [`scripts/tests/test_examples.py`](../../scripts/tests/test_examples.py).

## Shared workflow

```mermaid
flowchart LR
    Base["Baseline Candidate (c0)"]
    Diag["Controlled Diagnosis (diagnosis.diagnose)"]
    Reg["Regression Candidate Caught (Screening / Paired Bootstrap)"]
    Partial["Partial Fix Rejected (Guardrail Violation)"]
    Fix["Guided Layer-Locked Fix (Passes Selection + Guardrails)"]
    Blind["One-Time blind_test() Promotion"]
    Hitl["Disjoint HITL Fit and Report"]

    Base --> Diag
    Base --> Reg
    Diag --> Partial
    Diag --> Fix
    Fix --> Blind --> Hitl
```

---

## Case Study 1: Fundep Proposal Evaluator

Replays the legacy aggregate-only scoring bug across **18 independent synthetic grant calls** (36 proposals; `dev=14`, `selection=14`, `test=8`, split by call `group_id`) plus a **disjoint 10-call HITL split** (20 proposals).

- Spec: [`fundep_spec.json`](fundep_spec.json) (strictly valid under `evaldesign.spec`)
- Script: [`fundep_regression_study.py`](fundep_regression_study.py)
- Verified output: [`fundep_results.json`](fundep_results.json)
- Live repo integration: [`barreag/ai-fundep-agent`](https://github.com/barreag/ai-fundep-agent) (`eval/run_evaldesign_harness.py` executes the real `src.scoring.eligibility.avaliar_elegibilidade` gate against `evaldesign`)

### Reproduce

```bash
evaldesign validate --spec examples/regression_case_study/fundep_spec.json
python3 examples/regression_case_study/fundep_regression_study.py
```

### Diagnosis and hill-climbing results

`evaldesign.diagnosis.diagnose` isolates a failing high-quality over-budget proposal on `eligibility_gate`:

- `cause`: `structure`
- `recommended_layer`: `structure`
- `end_to_end_ceiling_gain`: `1.0`

| Stage | Candidate | Status | Outcome delta (vs `c0`) | 95% cluster bootstrap CI | Key reason / guardrail check |
|---|---|---|---:|---|---|
| Baseline | `c0`: `aggregate_only`, threshold `80` | `baseline` | `0.000` | — | Approves over-budget, unsigned, and unresolved proposals |
| Regression | `c1`: `aggregate_only`, threshold `65` | `early_stopped` | `-0.667` | — | Caught early on screening (approves low-quality eligible proposals) |
| Partial fix | `c2`: `budget_gate_only`, threshold `80` | `rejected` | `+0.214` | `[0.071, 0.429]` | Rejected for `guardrail violation`: `escaped_ineligible_approval` = `0.286` (limit `0.0`) |
| Guided fix | `c3`: `gated_with_hitl`, threshold `80` | `accepted` | `+0.500` | `[0.214, 0.786]` | `7` improved, `0` regressed, `0` guardrail violations |

### One-time blind test (`test` split: 8 proposals across 4 calls)

| Metric | Baseline (`c0`) | Final (`c3`) | Delta (95% CI) |
|---|---:|---:|---|
| `decision_accuracy` | `0.250` | `1.000` | `+0.750` (`[0.500, 1.000]`, `accepted: true`) |
| `escaped_ineligible_approval` | `0.750` | `0.000` | `-0.750` (meets limit `0.0`) |
| `eligibility_evidence_rate` | `1.000` | `1.000` | `0.000` |
| `quality_independence` | `1.000` | `1.000` | `0.000` |

### Disjoint HITL report (`n=8`, `max_escaped_error=0.05`, `capacity=0.65`, `audit_rate=0.05`)

- `status`: `ok`, `meets_constraints`: `true`, `threshold`: `0.1`
- `coverage`: `0.625`, `review_load`: `0.375` (`0.40625` expected with 5% random audits)
- `escaped_error_rate`: `0.0`, `escalation_recall`: `1.0`, `escalation_precision`: `1.0`
- Runtime routing via `hitl.decide`: unresolved sample -> `escalate` (`hard_rule`); eligible low-risk sample -> `accept` (`below_threshold`).

---

## Case Study 2: Supply-Chain Disruption Monitor

Demonstrates `evaldesign.evidence`, `evaldesign.monitoring`, and `evaldesign.ranking` on **18 synthetic multi-tier incidents** (18 independent `group_id`s: `dev=6`, `selection=6`, `test=6`) plus a 3-claim citation audit regression check.

- Script: [`supply_chain_regression_study.py`](supply_chain_regression_study.py)
- Verified output: [`supply_chain_results.json`](supply_chain_results.json)
- Live repo integration: [`barreag/supply-chain-kg`](https://github.com/barreag/supply-chain-kg) imports `evaldesign.evidence` and `evaldesign.monitoring` directly from the packaged `design-ai-evals` dependency (no duplicate copies)

### Reproduce

```bash
python3 examples/regression_case_study/supply_chain_regression_study.py
```

### Part A: Evidence audit regression catch (`evaldesign.evidence.audit`)

| Run | Backed / asserted | `evidence_backed_rate` | Flagged claims |
|---|---:|---:|---|
| Clean research run | `3 / 3` | `1.000` | None |
| Regressed run | `0 / 3` | `0.000` (`-1.000`) | `c1` illustrative (`no qualifying citation`), `c2` unverified (`no qualifying citation`), `c3` conflict (`contradictory evidence`) |

### Part B: Confirmed-only ablation (`evaldesign.monitoring.backtest_suite`, `k=2`, 18 groups)

| Policy | Recall@2 | Delta vs confirmed-only | 95% cluster bootstrap CI |
|---|---:|---:|---|
| Confirmed-only (`--min-level confirmed`) | `0.500` | — | — |
| All levels (`confirmed`..`speculative`) | `1.000` | `+0.500` | `[0.278, 0.722]` (`promotion_eligible: true`) |

### Part C: Fixed-budget ranking regression and guided improvement (`k=1`)

- **Regression catch on `test` split (6 incidents):** increasing `hop_penalty` from `0.1` to `0.5` drops Recall@1 from `0.333` (`4` false alerts) to `0.000` (`6` false alerts), delta `-0.333` (95% CI `[-0.667, 0.000]`).
- **Development sweep (`dev` split, 6 incidents):**

| `hop_penalty` | Dev Recall@1 | Dev false alerts | Missed incidents |
|---:|---:|---:|---|
| `0.1` (default baseline) | `0.333` | `4` | `inc-03`..`inc-06` |
| `0` (selected) | `1.000` | `0` | None |
| `0.25` | `0.000` | `6` | `inc-01`..`inc-06` |
| `0.5` | `0.000` | `6` | `inc-01`..`inc-06` |

- **One-time blind test (`test` split, 6 independent groups, `promoted: true`):**

| Metric | Baseline (`hop_penalty=0.1`) | Final (`hop_penalty=0`) | Delta (95% CI) |
|---|---:|---:|---|
| `recall_at_1` | `0.333` | `1.000` | `+0.667` (`[0.333, 1.000]`, `accepted: true`) |
| `false_alerts` (mean/incident) | `0.667` | `0.000` | `-0.667` |
| `unknown` / `untraced` | `0.000` / `0.000` | `0.000` / `0.000` | `0.000` |

> All numbers above come from deterministic synthetic scenarios designed to illustrate the mechanics of regression detection and safe promotion. Real-world deployment requires independently labeled, multi-entity held-out benchmarks.
