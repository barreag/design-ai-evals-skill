# design-ai-evals

An agent skill and zero-dependency Python toolkit for designing evaluation functions for AI systems: defining outcome KPIs and guardrails, discovering failure modes, writing module contracts and graders, calibrating binary LLM judges, diagnosing root causes before optimizing, hill climbing safely on group-isolated splits, and fitting runtime human-in-the-loop (HITL) escalation thresholds.

The core requires only **Python 3.9+ and the standard library**. Every core command and worked example runs completely offline using the bundled synthetic assets in [`assets/`](assets/)—no external repositories, API keys, or third-party packages required.

## How the skill works

### End-to-end 10-step eval design and feedback loop

```mermaid
flowchart TD
    subgraph DefineDiscover["Phase 1: Define and Discover"]
        S1["1. Define Decision, 1 Outcome KPI, Guardrails, and Baseline"]
        Ev["Incomplete Ground Truth: Run Evidence Audit (evidence CLI)"]
        S2["2. Decompose into Standalone Modules and Spans"]
        S3["3. Discover Failure Modes and First Failing Module (Review 2-3 Real Failures)"]
    end

    subgraph MeasureValidate["Phase 2: Measure and Diagnose"]
        S4["4. Write Module Contracts, Code Graders, and Calibrated Binary Judges"]
        S5["5. Controlled Replay Diagnosis (Find Root Layer)"]
        S6["6. Compose Gated Reward (Gates + Deterministic Credit + Capped Judge)"]
    end

    subgraph OptimizePromote["Phase 3: Optimize and Promote Safely"]
        S7["7. Group-Split Data and Hill Climb One Layer at a Time"]
        S8["8. Paired Bootstrap, Guardrail Check, Pareto View, and 1x Blind Test"]
    end

    subgraph OperateLoop["Phase 4: Operate and Close the Loop"]
        S9["9. Fit Runtime HITL Escalation Thresholds and Random Audits"]
        S10["10. Feed Corrections, Audit Misses, and Prod Failures Back to Step 3"]
    end

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9 --> S10
    S1 -.->|"No final answer labels"| Ev -.-> S4
    S10 -->|"New traces (never blind test)"| S3
```

### Controlled failure-diagnosis decision flow

Before optimizing a failing module, [`evaldesign.diagnosis.diagnose`](scripts/evaldesign/diagnosis.py) replays the module from saved inputs, changing one thing at a time, and [`summarize_diagnoses`](scripts/evaldesign/diagnosis.py) orders fixes from cheapest/foundational to most expensive:

```mermaid
flowchart TD
    Start["Failing Trace -> First Failing Module (Saved Inputs)"]
    CheckEval{"1. check_eval: Is grader faulty?"}
    FixGrader["Cause: eval -> Fix and Recalibrate Grader First"]
    BaseReplay{"2. baseline replay: Fails consistently?"}
    Probes["3. Run Independent 1-Change Probes + Ceiling Probe"]
    ProbeList["Interventions: repaired_structure (optional), correct_inputs, ideal_instructions, stronger_model; Ceiling: substitute_correct_output"]
    Resolve{"4. Which probes pass all repeats?"}
    NonModel["Target Cheaper Layer: structure, inputs, or instructions"]
    ModelFix["Target Layer: model"]
    Inconc["Cause: inconclusive (Manual investigation or combined experiment)"]
    Ceiling{"5. Ceiling gain at or above min_ceiling_gain?"}
    Act["Prioritize Layer Order: grader -> structure -> inputs -> instructions -> model"]
    LowPrio["Flag low_priority: Module Fix Barely Moves Outcome KPI"]

    Start --> CheckEval
    CheckEval -->|"Yes"| FixGrader
    CheckEval -->|"No"| BaseReplay
    BaseReplay -->|"No (passes)"| Inconc
    BaseReplay -->|"Yes"| Probes
    Probes --> ProbeList --> Resolve
    Resolve -->|"Exactly 1 non-model probe (even if stronger_model also passes)"| NonModel
    Resolve -->|"Only stronger_model"| ModelFix
    Resolve -->|"Zero, multiple non-model, partial, or errored probes"| Inconc
    NonModel --> Ceiling
    ModelFix --> Ceiling
    Ceiling -->|"Yes"| Act
    Ceiling -->|"No"| LowPrio
```

### Constrained hill-climbing and split isolation

[`evaldesign.hillclimb.HillClimber`](scripts/evaldesign/hillclimb.py) prevents data leakage, reward hacking, and blind-test reuse by isolating groups, freezing the grader fingerprint, enforcing one editable layer per round, and gating promotions on paired cluster bootstrapping:

```mermaid
flowchart LR
    Data["Labeled Records with group_id"]
    Split["group_split (No Group Leaks)"]
    Dev["dev Split"]
    Sel["selection Split"]
    Test["test Split (Blind)"]
    Prop["Proposer (Sees dev Traces, Archive, and Aggregate Selection Only)"]
    Locks["Scope & Integrity Guards: 1 Editable Layer, Frozen grader_fingerprint, Token/Cost Budget"]
    Screen["Cheap Screen on Fixed Selection Subset (Early Stop if Regressing)"]
    FullSel["Full Selection Eval: Paired Cluster Bootstrap (at least 2 groups) + Guardrails"]
    HumanAudit["Human Audit Hook (Never Shown to Proposer)"]
    Archive["Update Incumbent, Refresh dev Traces, Update Pareto Front"]
    Blind["One-Time blind_test() Locked by .blind-test Marker"]

    Data --> Split
    Split --> Dev
    Split --> Sel
    Split --> Test
    Dev --> Prop
    Prop --> Locks --> Screen
    Screen -->|"Passes screen"| FullSel
    FullSel -->|"Flipped cases"| HumanAudit
    FullSel -->|"Accepted"| Archive --> Prop
    Archive -->|"Search stops (completed, patience, or budget)"| Blind
    Test --> Blind
```

### Toolkit architecture and human-in-the-loop runtime loop

The offline evaluation toolkit produces versioned contracts and HITL policies consumed at runtime, where only live runtime signals are allowed to drive escalation:

```mermaid
flowchart LR
    subgraph Toolkit["EvalDesign Toolkit (Stdlib Core)"]
        Core["Spec, Reward, Calibration, Evidence (spec.py, reward.py, calibration.py, evidence.py)"]
        Opt["Diagnosis & Search (diagnosis.py, hillclimb.py)"]
        Adapters["Framework Wrappers: GEPA, DSPy, TRL GRPO + Lazy DeepEval and MLflow"]
        HitlFit["HITL Threshold Fitter (hitl.py: fit on fit split, report on disjoint split)"]
    end

    subgraph Runtime["Production Runtime & Feedback Loop"]
        Live["Live Output (trace_id, eval_run_id, module_id)"]
        Risk["Compute runtime_risk (Runtime Signals Only)"]
        Decide{"hitl.decide: Stale policy, hard_rule, or risk at or above threshold?"}
        Escalate["Escalate to Human Reviewer"]
        Sample{"Random Audit Sample (audit_rate)?"}
        Audit["Human Audit Sample"]
        Accept["Auto-Accept Output"]
        Close["Reviewer Corrections & Missed Errors -> Step 3 Error Discovery & HITL Refit"]
    end

    Core --> Opt
    Core --> Adapters
    Opt --> HitlFit
    HitlFit -->|"Versioned HITL Policy"| Decide
    Live --> Risk --> Decide
    Decide -->|"Yes"| Escalate --> Close
    Decide -->|"No"| Sample
    Sample -->|"Yes"| Audit --> Close
    Sample -->|"No"| Accept
    Close -.->|"Refit after system, data, or grader changes"| HitlFit
```

## Installation and setup

- **Requirements:** Python 3.9 or later. The core uses only the standard library; `deepeval` and `mlflow` are optional and lazily imported only when calling functions in [`scripts/evaldesign/adapters.py`](scripts/evaldesign/adapters.py).
- **Install as a shared Python package** (recommended when reusing graders across multiple agent repos without duplicating files):
  ```bash
  # Local editable install
  pip install -e .

  # From Git in another repo's pyproject.toml / requirements.txt
  pip install "design-ai-evals @ git+https://github.com/barreag/design-ai-evals-skill.git"
  ```
  Installing exposes both the `evaldesign` CLI (`evaldesign --help`, identical to `python3 scripts/cli.py --help`) and the `evaldesign` Python package (`from evaldesign import calibration, diagnosis, evidence, hillclimb, hitl, monitoring, ranking, reward, spec`).
- **For coding agents:** Copy or symlink this repository into your agent's skills directory (for example `.agents/skills/design-ai-evals/`), or point your agent directly at [`SKILL.md`](SKILL.md).
- **Without installing:** Run `python3 scripts/cli.py ...` from the repo root, or import programmatic primitives with `PYTHONPATH=scripts`.

## Cross-agent demonstrations and published regression case studies

The shared `evaldesign` package is consumed directly (no vendored grader copies) across two separate agent repositories, and self-contained offline reproductions live in [`examples/regression_case_study/`](examples/regression_case_study/README.md):

| Agent / case study | Shared modules used | Regression caught | Guided improvement (blind test) |
|---|---|---|---|
| **Fundep Proposal Evaluator** ([`fundep_regression_study.py`](examples/regression_case_study/fundep_regression_study.py), live in [`barreag/ai-fundep-agent`](https://github.com/barreag/ai-fundep-agent)) | `spec`, `reward`, `diagnosis`, `hillclimb`, `hitl` | `c1` threshold drop (`>=65`) `early_stopped` (`-0.667`); `c2` budget-only fix `rejected` by `escaped_ineligible_approval` guardrail (`0.286 > 0.0`) | `c3` hard eligibility gates + HITL: `0.250 -> 1.000` (`+0.750`, 95% CI `[0.500, 1.000]`), escaped approvals `0.750 -> 0.000`, HITL `escaped_error_rate = 0.0` |
| **Supply-Chain Disruption Monitor** ([`supply_chain_regression_study.py`](examples/regression_case_study/supply_chain_regression_study.py), live in [`barreag/supply-chain-kg`](https://github.com/barreag/supply-chain-kg)) | `evidence`, `monitoring`, `ranking`, `hillclimb` | Evidence run drops `3/3 -> 0/3` backed (`illustrative`, `unverified`, `contradicts`); `hop_penalty=0.5` drops test Recall@1 `0.333 -> 0.000` (`4 -> 6` false alerts) | Confirmed-only ablation `+0.500` Recall@2 (CI `[0.278, 0.722]`); `hop_penalty=0` promoted: Recall@1 `0.333 -> 1.000` (`+0.667`, 95% CI `[0.333, 1.000]`, `0` false alerts) |

See [`examples/regression_case_study/README.md`](examples/regression_case_study/README.md) for full tables, Mermaid flow, and reproducible commands. Checked-in artifacts ([`fundep_results.json`](examples/regression_case_study/fundep_results.json), [`supply_chain_results.json`](examples/regression_case_study/supply_chain_results.json)) are regression-tested by [`scripts/tests/test_examples.py`](scripts/tests/test_examples.py).

## Quick start (offline and standalone)

Run these commands from the repository root. Outputs are written to `/tmp/...` so the skill directory stays clean.

### 1. Run the end-to-end synthetic demo

Exercises judge calibration, spec validation, group splitting, failure diagnosis, 3-round layer-locked hill climbing, one-time blind testing, HITL threshold fitting, and GRPO zero-variance checking on a synthetic quote-gap explanation task:

```bash
python3 scripts/cli.py demo --out-dir /tmp/eval-demo
```

### 2. Run each core CLI command individually

```bash
# Validate a contract spec
python3 scripts/cli.py validate --spec assets/synthetic-spec.json

# Score per-check JSONL records into gated rewards and feedback
python3 scripts/cli.py evaluate \
  --spec assets/synthetic-spec.json \
  --records assets/synthetic-records.jsonl \
  --eval-run-id run-001

# Calibrate a binary LLM judge (Pass = positive class) with Rogan-Gladen correction
python3 scripts/cli.py calibrate \
  --records assets/synthetic-judge-test.jsonl \
  --observed-pass-rate 0.85 \
  --production-n 200

# Group-aware split into dev, selection, and test JSONL files
python3 scripts/cli.py split \
  --records assets/synthetic-records.jsonl \
  --out-dir /tmp/eval-splits

# Fit a HITL threshold and evaluate it on a disjoint report split (using files from demo)
python3 scripts/cli.py hitl \
  --fit /tmp/eval-demo/hitl_fit.jsonl \
  --report /tmp/eval-demo/hitl_report.jsonl \
  --policy-version v1 \
  --max-escaped-error 0.10 \
  --capacity 0.5 \
  --audit-rate 0.05

# Check GRPO rollout groups for zero reward variance
printf '[[0, 0, 0], [0, 0.5, 1], [1, 1, 1]]\n' > /tmp/eval-rewards.json
python3 scripts/cli.py variance --rewards /tmp/eval-rewards.json

# Audit a research run without final answer labels (schema in references/evidence.md)
cat <<'EOF' > /tmp/eval-evidence.json
{
  "tasks": {"t1": "Verify a factual claim from retrieved documents"},
  "documents": [{"task_id": "t1", "source_id": "doc-1"}],
  "claims": [{
    "source": "Entity A",
    "relation": "reported",
    "target": "Metric X",
    "inferred": false,
    "evidence": [{
      "source_id": "doc-1",
      "url": "https://example.org/doc-1",
      "excerpt": "Entity A reported Metric X.",
      "verified": true,
      "illustrative": false,
      "stance": "supports",
      "publisher": "Example Publisher",
      "published": "2025-02-01"
    }]
  }]
}
EOF
python3 scripts/cli.py evidence --run /tmp/eval-evidence.json
```

## CLI and Python toolkit reference

### Core CLI commands (`scripts/cli.py`)

| Command | Purpose | Backing module |
|---|---|---|
| `demo` | Run the complete offline synthetic worked example | [`scripts/evaldesign/example.py`](scripts/evaldesign/example.py) |
| `validate` | Strictly validate a JSON evaluation contract spec | [`scripts/evaldesign/spec.py`](scripts/evaldesign/spec.py) |
| `evaluate` | Score per-check JSONL records into gated rewards and feedback | [`scripts/evaldesign/reward.py`](scripts/evaldesign/reward.py) |
| `calibrate` | Compute TPR/TNR, Wilson CIs, and Rogan–Gladen correction (`Pass` = positive) | [`scripts/evaldesign/calibration.py`](scripts/evaldesign/calibration.py) |
| `split` | Partition records by whole `group_id` into `dev`/`selection`/`test` splits | [`scripts/evaldesign/hillclimb.py`](scripts/evaldesign/hillclimb.py) |
| `hitl` | Fit a runtime HITL threshold and evaluate on a disjoint report split | [`scripts/evaldesign/hitl.py`](scripts/evaldesign/hitl.py) |
| `variance` | Check GRPO rollout groups for (near-)zero reward variance | [`scripts/evaldesign/reward.py`](scripts/evaldesign/reward.py) |
| `evidence` | Audit a research run's citations and coverage without answer labels | [`scripts/evaldesign/evidence.py`](scripts/evaldesign/evidence.py) |

### Python-only primitives (`PYTHONPATH=scripts`)

- **Failure diagnosis:** `evaldesign.diagnosis.{diagnose, summarize_diagnoses}`
- **Hill climbing and stats:** `evaldesign.hillclimb.{HillClimber, paired_bootstrap, guardrail_violations, pareto_front, flipped_cases}`
- **Optimizer/RL wrappers and failure aggregation:** `evaldesign.reward.{gepa_evaluator, dspy_metric, trl_reward, summarize_failures, first_failing_module}`
- **HITL runtime routing and risk curves:** `evaldesign.hitl.{risk_coverage, runtime_risk, decide}`
- **Optional observability/eval adapters:** `evaldesign.adapters.{deepeval_metric, mlflow_scorer, log_mlflow, annotate_mlflow_trace}`

See [`references/tools.md`](references/tools.md) for detailed contracts and [`references/tool-mapping.md`](references/tool-mapping.md) for the default DeepEval and MLflow mapping.

## Repository structure

| Path | Description |
|---|---|
| [`SKILL.md`](SKILL.md) | Skill entry point for coding agents and the 10-step evaluation procedure |
| [`pyproject.toml`](pyproject.toml) | Zero-dependency package definition exporting `evaldesign` library and `evaldesign` CLI |
| [`scripts/cli.py`](scripts/cli.py), [`scripts/evaldesign/cli.py`](scripts/evaldesign/cli.py) | Unified CLI wrapper and packaged `evaldesign` console entry point |
| [`scripts/evaldesign/`](scripts/evaldesign/) | Core stdlib modules: `common.py`, `spec.py`, `reward.py`, `calibration.py`, `diagnosis.py`, `hillclimb.py`, `hitl.py`, `evidence.py`, `adapters.py`, `example.py` |
| [`scripts/evaldesign/monitoring.py`](scripts/evaldesign/monitoring.py), [`ranking.py`](scripts/evaldesign/ranking.py) | Optional domain extension for point-in-time disruption monitoring and hop-penalty search |
| [`scripts/tests/`](scripts/tests/) | `test_evaldesign.py` (core + optional adapter tests), `test_monitoring.py` (domain extension tests), and `test_examples.py` (case study artifact verification) |
| [`examples/regression_case_study/`](examples/regression_case_study/README.md) | Self-contained Fundep and supply-chain regression case studies, specs, and verified JSON results |
| [`references/`](references/) | [`tools.md`](references/tools.md), [`tool-mapping.md`](references/tool-mapping.md), [`evidence.md`](references/evidence.md), [`sources.md`](references/sources.md), and bundled guides from [ai-evals-course/evals-skills](https://github.com/ai-evals-course/evals-skills) ([`ATTRIBUTION.md`](references/evals-skills/ATTRIBUTION.md)) |
| [`assets/`](assets/) | Bundled synthetic examples: [`synthetic-spec.json`](assets/synthetic-spec.json), [`synthetic-records.jsonl`](assets/synthetic-records.jsonl), [`synthetic-judge-test.jsonl`](assets/synthetic-judge-test.jsonl) |

## Running tests

```bash
cd scripts && python3 -m unittest discover -s tests
```

You can also run `python3 -m unittest discover -s scripts/tests -v` from the repository root. The two optional adapter tests (`test_deepeval`, `test_mlflow`) skip automatically when `deepeval` or `mlflow` is not installed.

## Optional domain extension: early-warning disruption monitoring

`backtest` ([`scripts/evaldesign/monitoring.py`](scripts/evaldesign/monitoring.py)) and `rank-search` ([`scripts/evaldesign/ranking.py`](scripts/evaldesign/ranking.py)) are an optional domain-specific extension for point-in-time, fixed-budget early-warning monitoring on dated supply-chain graphs. They are **not** required to use the core evaluation skill.

```bash
# Single incident backtest
python3 scripts/cli.py backtest --case <case.json> --k 5

# Multi-incident suite backtest (with optional --min-level confirmed baseline)
python3 scripts/cli.py backtest --suite <suite.json> --k 3

# Grouped hop-penalty search (--history enables selection; --final runs the blind test once)
python3 scripts/cli.py rank-search --suite <suite.json> --k 3 [--history <search.jsonl>] [--final]
```

See [`scripts/tests/test_monitoring.py`](scripts/tests/test_monitoring.py) for complete self-contained fixture examples of the input schemas, and see [`SKILL.md`](SKILL.md#early-warning-with-incomplete-outcomes) and [ranking guidance](SKILL.md#tune-disruption-ranking) for methodological details. External suites such as [supply-chain-kg](https://github.com/barreag/supply-chain-kg) follow this schema as an optional external example.

## License

MIT ([`LICENSE`](LICENSE)), except `references/evals-skills/`, which keeps its Apache License 2.0 ([`references/evals-skills/LICENSE`](references/evals-skills/LICENSE)).
