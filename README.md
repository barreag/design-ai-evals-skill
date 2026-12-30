# design-ai-evals

An agent skill for designing evaluation functions for AI systems: defining outcome KPIs and guardrails, discovering failure modes, writing module contracts and graders, validating LLM judges, diagnosing failures, hill climbing safely, and setting human review thresholds.

## Contents

- `SKILL.md`: the skill itself, the entry point for coding agents.
- `scripts/`: the `evaldesign` Python toolkit, a CLI (`cli.py`) and tests.
- `references/`: tool usage, the DeepEval and MLflow mapping, sources, and bundled guides from [ai-evals-course/evals-skills](https://github.com/ai-evals-course/evals-skills) (Apache 2.0, see `references/evals-skills/ATTRIBUTION.md`).
- `assets/`: synthetic example data. All examples use public or synthetic data.

## Use

Copy this folder into your agent's skills directory, for example `.agents/skills/design-ai-evals/`, or point your agent at `SKILL.md`.

Run the tests with `cd scripts && python3 -m unittest discover -s tests`.

## Evaluate disruption monitoring

With the [supply-chain-kg](https://github.com/barreag/supply-chain-kg) repository checked out
alongside this one, run these commands from the skill root.

```bash
suite=../supply-chain-kg/data/samples/backtest_suite.json
python3 scripts/cli.py backtest --suite "$suite" --k 3
python3 scripts/cli.py rank-search --suite "$suite" --k 3
```

The first command measures exposure recall and analyst workload. The second compares
how strongly to discount longer supply paths at the same alert budget. The example
suite is development data. See [ranking guidance](SKILL.md#tune-disruption-ranking)
for grouped selection and blind testing.

## License

MIT, except `references/evals-skills/`, which keeps its Apache License 2.0.
