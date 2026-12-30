# Sources

## From goals to metrics
- Rodden, Hutchinson, and Fu (Google), *Measuring the User Experience on a Large Scale* (HEART; Goals-Signals-Metrics), 2010. https://research.google/pubs/measuring-the-user-experience-on-a-large-scale-user-centered-metrics-for-web-applications/
- Amazon, *2009 Letter to Shareholders*, on focusing on controllable inputs, 2010. https://ir.aboutamazon.com/files/doc_financials/annual/AMZN_Shareholder-Letter-2009-(final).pdf
- Amplitude, *North Star Playbook*. https://amplitude.com/north-star
- Deng and Shi, *Data-Driven Metric Development for Online Controlled Experiments: Seven Lessons Learned*, 2016. https://exp-platform.com/Documents/2016KDDMetricDevelopmentLessonsDengShi.pdf
- Google, *Rules of Machine Learning*. https://developers.google.com/machine-learning/guides/rules-of-ml
- Breck et al. (Google), *The ML Test Score*, 2017. https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/
- Huyen, *AI Engineering*, 2025, chapter summaries. https://github.com/chiphuyen/aie-book
- Google PAIR, *People + AI Guidebook: User Needs + Defining Success*. https://pair.withgoogle.com/guidebook-v2/chapter/user-needs/

## Modules and error analysis
- Khattab et al., *DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines*, 2023. https://arxiv.org/abs/2310.03714
- Zaharia et al., *The Shift from Models to Compound AI Systems*, 2024. https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/
- Ng, *Improve agentic performance with evals and error analysis*, part 1 and part 2, 2025. https://www.deeplearning.ai/the-batch/improve-agentic-performance-with-evals-and-error-analysis-part-1/ and https://www.deeplearning.ai/the-batch/improve-agentic-performance-with-evals-and-error-analysis-part-2/
- Cemri et al., *Why Do Multi-Agent LLM Systems Fail?* (MAST), 2025. https://arxiv.org/abs/2503.13657
- Yao et al., *τ-bench*, 2024. https://arxiv.org/abs/2406.12045
- Shankar et al., *Who Validates the Validators?*, 2024. https://arxiv.org/abs/2404.12272

## Rewards and reinforcement learning
- Lambert et al., *Tulu 3* (reinforcement learning with verifiable rewards), 2024. https://arxiv.org/abs/2411.15124
- Shao et al., *DeepSeekMath* (GRPO), 2024. https://arxiv.org/abs/2402.03300
- Lightman et al., *Let's Verify Step by Step*, 2023. https://arxiv.org/abs/2305.20050
- Gunjal et al., *Rubrics as Rewards*, 2025. https://arxiv.org/abs/2507.17746
- Gao, Schulman, and Hilton, *Scaling Laws for Reward Model Overoptimization*, 2022. https://arxiv.org/abs/2210.10760
- Skalse et al., *Defining and Characterizing Reward Hacking*, 2022. https://arxiv.org/abs/2209.13085
- Mahmoud et al., *Reward Hacking in Rubric-Based Reinforcement Learning*, 2026. https://arxiv.org/abs/2605.12474
- Achiam et al., *Constrained Policy Optimization*, 2017. https://arxiv.org/abs/1705.10528
- Wang et al., *Auditing Harness Tampering in Self-Improving Agents*, 2026. https://arxiv.org/abs/2609.00069

## Optimization without weight updates
- Agrawal et al., *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*, 2025. https://arxiv.org/abs/2507.19457
- Lee et al., *Meta-Harness: End-to-End Optimization of Model Harnesses*, 2026. https://arxiv.org/abs/2603.28052
- Zhang et al., *Darwin Gödel Machine*, 2025. https://arxiv.org/abs/2505.22954
- Xu et al., *Harness²: Recursive Agent Harnessing for an Open World*, 2026. https://arxiv.org/abs/2610.14224
- Dwork et al., *Generalization in Adaptive Data Analysis and Holdout Reuse*, 2015. https://arxiv.org/abs/1506.02629
- Miller, *Adding Error Bars to Evals*, 2024. https://arxiv.org/abs/2411.00640

**Choosing an optimization approach.** Prefer offline optimization on an evaluation set for repeated tasks. Harness² adapts the harness to each task at test time through Propose–Probe–Compose: a reference execution, two candidate executions, and an execution of the composed harness, so even (k=1) uses four executions. Reserve this kind of per-task adaptation for unusual, high-value cases. In either setting, fix structural problems before tuning prompts.

## Human review
- Geifman and El-Yaniv, *Selective Classification for Deep Neural Networks*, 2017. https://arxiv.org/abs/1705.08500
- Mozannar and Sontag, *Consistent Estimators for Learning to Defer to an Expert*, 2020. https://arxiv.org/abs/2006.01862
- Angelopoulos et al., *Conformal Risk Control*, 2022. https://arxiv.org/abs/2208.02814
- Jung, Brahman, and Choi, *Trust or Escalate*, 2024. https://arxiv.org/abs/2407.18370
- Google PAIR, *People + AI Guidebook: Errors + Graceful Failure*. https://pair.withgoogle.com/guidebook-v2/chapter/errors-failing/

## Existing playbooks
- *evals-skills*: see `evals-skills/ATTRIBUTION.md`.
- Anthropic skill-creator: https://github.com/anthropics/skills/blob/main/skills/skill-creator/SKILL.md
- OpenAI Cookbook, *Build an Agent Improvement Loop with Traces, Evals, and Codex*: https://developers.openai.com/cookbook/examples/agents_sdk/agent_improvement/guides/agent_improvement_loop/readme
- OpenAI Cookbook, *Measure cost and quality on the same support tickets*: https://developers.openai.com/cookbook/examples/agent_optimization/readme
