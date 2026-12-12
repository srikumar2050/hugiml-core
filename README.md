# HUGIML Interactive Demos

Explore HUGIML through interactive benchmark, causal-analysis, and governance dashboards, guided video demonstrations, and LLM-based model-review examples.

**Live site:** https://srikumar2050.github.io/hugiml-core/

## Interactive dashboards

### Benchmark analysis

- [Benchmark Analysis Dashboard](https://srikumar2050.github.io/hugiml-core/hugiml_benchmark_analysis_dashboard.html) real and synthetic benchmark analysis across predictive quality, timing, robustness, and model complexity.
- [OpenML-CC18 Benchmark Dashboard](https://srikumar2050.github.io/hugiml-core/openml_cc18_benchmark_dashboard.html) evaluation on OpenML-CC18 tasks using official task splits and matched comparisons.
- [TabZilla Benchmark Dashboard](https://srikumar2050.github.io/hugiml-core/tabzilla_benchmark_dashboard.html) matched TabZilla benchmark analysis.
- [PMLBmini Benchmark Dashboard](https://srikumar2050.github.io/hugiml-core/pmlbmini_benchmark_dashboard.html) PMLBmini binary-classification benchmark.
- [TabArena Official Leaderboard](https://srikumar2050.github.io/hugiml-core/tabarena_official_leaderboard_dashboard.html) official-reference Elo and metric comparisons.
- [Scalability Dashboard](https://srikumar2050.github.io/hugiml-core/hugiml_scalability_dashboard.html) fit-time and inference-latency scaling across data size and dimensionality.

### Causal analysis

- [Causal Investigation Studio Demo](https://srikumar2050.github.io/hugiml-core/hugiml_causal_dashboard_demo.html) shared-vocabulary T-HUG analysis with potential outcomes, repeated cross-fitting, DR/AIPW estimates, overlap sensitivity, interpretable regions, and matched T-learner comparisons.

### Governance

- [Governance Studio Demo](https://srikumar2050.github.io/hugiml-core/hugiml_governance_studio_demo.html) validation, representation review, data-quality analysis, monitoring, and case-level explanation views.

## Governed agentic data science

Run a synthetic churn workflow locally with deterministic experiments or three levels of Ollama-assisted model selection. Each run records the policy decisions, evaluation, and model audit artifacts. [Governed Agentic PoC](https://github.com/srikumar2050/hugiml-core/tree/governed-agentic-poc)

## Guided video demos

- [Open the guided video demos](https://srikumar2050.github.io/hugiml-core/videos/)

The video collection includes:

- HUGIML Overview
- Data Scientist Demo
- Data to Decision: Churn
- Interpretability Demo
- Stakeholder Demo
- Governance Demo

## LLM examples

- [LLM Chat Workbench](https://srikumar2050.github.io/hugiml-core/LLM/examples/hugiml_llm_chat_workbench_mock.html)
- [Lending Credit-Risk Assistant](https://srikumar2050.github.io/hugiml-core/LLM/examples/lending_credit_risk.html)
- [Card Default Assistant](https://srikumar2050.github.io/hugiml-core/LLM/examples/card_default_taiwan.html)

## Related resources

- [HUGIML documentation](https://hugiml-core.readthedocs.io/)
- [IEEE Access 2024 paper](https://doi.org/10.1109/ACCESS.2024.3455563)

Benchmark data and coverage are documented in the [package benchmark definitions](https://github.com/srikumar2050/hugiml-core/blob/main/experiments/benchmark/README.md#published-result-definitions). Each dashboard methodology describes its validation protocol; external result files include task coverage and exclusions. Model-inspection units are benchmark accounting units, not measured interpretation time.
