---
name: design-ai-evals
description: Use this when defining KPIs, evaluation functions, or rewards for an AI system and its modules, diagnosing failures, setting up hill climbing, or choosing human review thresholds.
---

# Design evaluation functions for AI systems

Define how to measure an AI system, turn those measurements into a reward, improve the system safely, and decide when a person must review its output. All numeric defaults below and in the tools are starting heuristics, not established standards. Use public or synthetic data in shared examples.

## How to work with the user

Anchor every question on the decision that the system's output supports. Ask **one question at a time**, and skip anything already known. Restate the plan in plain language before building. Walk through **2–3 real failure examples** with the user before implementing a harness for a specific system.

The bundled copies in `references/evals-skills/` hold the detailed procedures for individual evaluation tasks. Hand off to them at the steps indicated; see `references/evals-skills/ATTRIBUTION.md`. Tool usage is in `references/tools.md`. DeepEval and MLflow are the default implementation mapping (`references/tool-mapping.md`); other stacks can use the same contracts.

## Research with incomplete ground truth

When users cannot validate the final answer, review the research process and collected evidence. Use [the evidence audit](references/evidence.md) before designing answer graders. Review a supported claim, an unsupported claim and a conflict when available. Trace gaps to planning, retrieval, extraction or verification. Keep answer metrics on independently labeled subsets only. Require both coverage and supported discovery counts alongside the backed rate before accepting improvements. Audit a random sample of passes against original documents.

## Audit an existing suite first

Replay the default entry point and record the revision, case IDs, grader version and per-case results. Test each grader with a known good output and a targeted corruption (wrong direction, missing evidence, unrelated context). Report missing labels as unscored and show coverage separately. Record which checks changed under each corruption. Keep grader repairs separate from system changes and rerun the baseline after repairs.

Group related cases by shared evidence before splitting. With one independent group, report descriptive regressions only. The toolkit blocks promotion because resampling a single group always returns the same gain. More groups still require a precision check. For stochastic agents, repeat trials per task and distinguish success on any attempt from reliability across attempts.

## Procedure

1. **Define the decision, one outcome KPI, and the baseline.** Ask who uses the output and what decision they make. Choose one outcome KPI with a formula, unit, and denominator, plus guardrails that must not degrade. If an evaluation setup already exists, optionally audit it with `references/evals-skills/eval-audit/guide.md`. Measure a simple baseline on the same cases. Turn only currently active improvements into time-bound OKR key results.
2. **List the modules.** Make each module runnable on its own from saved inputs, and log each as its own span with saved inputs and outputs. Group many similar agents into families.
3. **Discover failure modes.** Follow `references/evals-skills/error-discovery/guide.md` and its `review-loop.md`. If there are too few traces, bootstrap with `references/evals-skills/generate-synthetic-data/guide.md`. Record the **first failing module** in each failed trace along with the open note. Group notes into failure modes and count them. Walk through 2–3 real failures with the user and stop until they have reviewed them.
4. **Write module contracts and graders; validate judges.** For each module write: purpose, observed failure modes, primary KPI and why it should move the outcome KPI, guardrail, grader, target, and runtime escalation signal. Use shared checks within a family and add only the checks specific to each agent. Use code checks first (`references/evals-skills/write-code-eval/guide.md`), then one binary judge per semantic failure mode (`references/evals-skills/write-judge-prompt/guide.md`). Validate each judge with `references/evals-skills/validate-evaluator/guide.md`. **Pass is the positive class**: TPR is the share of human Passes the judge passes; TNR is the share of human Fails the judge fails. Use Rogan–Gladen to estimate the true pass rate. Pin the judge model and prompt versions. Save the contracts as JSON and run the validator.
5. **Diagnose important failures.** Before optimizing, replay the failing module from saved inputs, changing one thing at a time:
   - re-check the eval → the grader is wrong;
   - repair routing, control flow, or a tool interface → structure problem (use this when a step was skipped, looped, or sent to the wrong module);
   - supply correct inputs, context, or tool results → input problem;
   - supply ideal instructions → instruction problem;
   - swap in a stronger model → model limit;
   - substitute the correct module output downstream → ceiling on the end-to-end gain.

   Use `evaldesign.diagnosis.diagnose`. If the result is inconclusive, investigate manually or combine interventions only as a separate experiment. Move rules that the system repeatedly ignores into deterministic code.
6. **Compose the reward.** Hard gates set the reward to zero. Otherwise combine deterministic partial credit with a capped judge contribution (default 25%, always below 50%). Enforce guardrails as constraints. Return a scalar, per-module results, and written feedback. For later GRPO, check the share of rollout groups with zero reward variance.
7. **Hill climb within the diagnosed layer only.** Split cases into dev, selection, and blind test by group (for example customer, supplier, document, or conversation). Give the optimizer dev traces only. Fix structure and inputs before tuning prompts. Declare one editable layer per round, set a token or cost budget, screen cheaply, keep an archive, and stop when progress stalls. Freeze the grader. Prefer offline optimization across an evaluation set for repeated tasks. Use per-task test-time adaptation only for unusual, high-value cases; see `references/sources.md`.
8. **Accept or reject.** Promote a candidate only if the paired comparison on the selection split shows that the outcome KPI improved by more than noise and no guardrail regressed. Inspect cases that changed, especially regressions. Report quality versus cost as a Pareto view. Run the blind test once on the final candidate.
9. **Fit or refit human review thresholds.** Apply hard rules first. Fit the threshold with the lowest review load that meets a maximum escaped-error rate, or minimize expected cost when costs are known, subject to review capacity. Use only runtime signals. Randomly audit a sample of auto-accepted cases. Refit after the system, data, or grader changes.
10. **Close the loop.** Send reviewer corrections, missed errors found by audits, and new production failures back to step 3. Link every trace, check, human label, judge result, and review decision with `trace_id`, `eval_run_id`, and `module_id`. Keep final test data out of this loop; if test cases enter development, create a fresh blind test.

## Evaluation and reinforcement learning terms

| Evaluation | Reinforcement learning |
|---|---|
| Evaluation function | Reward |
| System or harness | Policy |
| Task run | Episode |
| End-to-end outcome KPI | Outcome reward |
| Module KPI | Process reward |
| Comparison with the baseline | Advantage |
| Per-module attribution and diagnosis | Credit assignment |
| Editable layer chosen by diagnosis | Restricted action space |
| Hard gates and guardrails | Constraints |
| Guardrails and independent audits | Protection against reward hacking |
| Selection and blind test sets | Held-out data for generalization |
| Human review threshold | Selective prediction or deferral |

The analogy has limits. Searching over prompts or harness code with frozen weights is black-box optimization, not gradient-based reinforcement learning. GRPO learns only from differences between rollouts of the same task: if every rollout in a group receives the same reward, there is no learning signal. Textual feedback helps reflective optimizers, but a standard GRPO reward function consumes only scalars.

## Reward and optimization details

- If all rollouts fail under a binary reward, add deterministic partial credit for intermediate results, use easier tasks or a curriculum, sample more rollouts, or fix the underlying issue first. Do not give credit for violating a hard safety or validity gate without an explicit decision.
- Score important modules both in isolation with saved correct inputs and end to end. Remove a module or replace it with the baseline to measure its contribution. For retrieval systems, separate retrieval quality from generation quality.
- Version the evaluation spec together with results. Changing the grader invalidates comparisons with earlier scores.

## Early warning with incomplete outcomes

For disruption monitoring, optimize known exposure recall at a fixed analyst budget.
Run `python3 scripts/cli.py backtest --case case.json --k 5` with a structured event,
dated sites, directed downstream links, target_kind and delayed outcomes. See
[screener contract](scripts/evaldesign/monitoring.py). Freeze the graph before the incident.
Use only available location and supplier fields. Check location-only and removed-link controls.

Assign confirmed, probable, plausible or speculative to each dated link. Preserve weak leads
for follow-up. Rank by event credibility times severity times a weakest-link weight
(1, .875, .75, .625 respectively), discounted by 10% per additional hop in the denominator.
Review traceability, depths reached, unresolved workload, known false alerts and days to disclosure.
Score yield only on reviewed actionable labels and Brier error only with separately supplied
exposure probabilities and known outcomes. Group evaluation by independent incidents.
Compare against confirmed-only screening and disclose historical source selection bias.

For multi-incident benchmarking, run `python3 scripts/cli.py backtest --suite suite.json --k 3`
(pass `--min-level confirmed` for the strict baseline). Group independent incidents by
`group_id` so paired cluster bootstrapping requires at least two independent groups before
treating a recall gain as promotion-eligible. Review recall curves across `k`, false-alert
burden, unresolved workload, pooled Brier error, and location-only recall alongside the
confirmed-only ablation.

### Tune disruption ranking

Run `python3 scripts/cli.py rank-search --suite cases.json --k 3`. Unmarked cases
are development only. Inspect misses and compare hop penalties 0.1, 0, 0.25 and 0.5
at the same alert budget. Use externally assigned case-level split values dev,
selection and test for fresh groups, with stable case_id and group_id. Include at least one
known positive per incident. Keep prior development incidents in dev.

Pass `--history search.jsonl` for a grouped search. The experiment freezes the recall
grader and constrains false alerts, unresolved alerts and missing path citations.
Use `--final` once with the same history path after freezing the suite and budget.
Only deploy selected.structure.hop_penalty when promoted is true. Preserve the history
and blind-test marker. A previously inspected suite cannot establish out-of-sample gains.
