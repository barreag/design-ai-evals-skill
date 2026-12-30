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

## License

MIT, except `references/evals-skills/`, which keeps its Apache License 2.0.
