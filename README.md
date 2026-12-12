# HUGIML - Analytical Intelligence for Governed Agentic Data Science

**Interpretable machine learning. Causal intelligence. Governed analytical workflows.**

HUGIML-Core is a research-backed machine learning engine that combines discriminative pattern discovery, interpretable predictive modeling, causal effect estimation and model governance.

This reference proof of concept demonstrates how HUGIML-Core can power agentic data science and enterprise decision intelligence through structured, human-readable analytical evidence.

## Strategic positioning

**HUGIML is the analytical engine, not the agent orchestration platform.**

Enterprise AI agents need more than predictions and generated code. They need reliable statistical computation, interpretable model evidence, intervention analysis and auditable results.

HUGIML brings these capabilities together through a common analytical engine, enabling enterprises to integrate them into their preferred AI agents, automated workflows and decision intelligence platforms.

- **Predictive intelligence:** classification and complexity-aware model selection.
- **Knowledge discovery:** discriminative patterns, interactions and human-readable rules.
- **Causal intelligence:** treatment-effect estimation and heterogeneous intervention analysis.
- **Governance:** subgroup evaluation, model cards and structured audit artifacts.
- **Auditability evidence:** reference comparisons that make rule overlap and prediction-evidence volume visible, including against a fixed XGBoost baseline.
- **Agent interoperability:** programmatic analytical capabilities independent of orchestration frameworks.

## Architecture

```mermaid
flowchart TD
 A[Business objective] --> B[Static workflow or local LLM]
 B --> C[Bounded experiment selection and validation]
 C --> D[HUGIML-Core]
 D --> E[Predictive models and interpretable patterns]
 D --> F[Causal effect estimates]
 D --> G[Governance and audit artifacts]
 E --> H[Evidence-backed analytical report]
 F --> H
 G --> H
```

This standalone reference implementation uses the released HUGIML-Core package. It requires no separate agent package, orchestration framework or changes to the core library or its inference assistant.

## Demonstration

One synthetic customer-churn dataset carries the demonstration end to end: risk prediction and complexity-aware model selection, decision rules and subgroup performance, a logistic-regression comparison, and T-HUG treatment-effect estimation (heterogeneous effects against synthetic ground truth) for the same customers' retention offer.

Two execution modes are available:

- **Static (default):** a deterministic, evidence-responsive workflow that requires no LLM, API key or network access after installation.
- **Ollama (optional):** local LLM-driven selection of bounded model experiments using validation metrics and pattern evidence.

Statistical computation, final-test evaluation and governance remain deterministic in both modes.

## Governed autonomy levels

The policy file controls which decisions the local model can make. Level 1 is the default.

| Level | Agent choices | Selection rule |
| --- | --- | --- |
| 1 | Which experiment to run next | Prefer fewer mined patterns within 0.01 validation AUC of the best candidate. |
| 2 | Next experiment and selection metric | Use AUC, recall, or expected calibration error (ECE). Prefer fewer patterns within 0.01 of the best eligible metric value. |
| 3 | Next experiment, metric, tolerance, and tie-break | Select the strongest eligible metric value or prefer fewer patterns within the selected tolerance. |

All candidates need a successful save and reload check. Levels 2 and 3 evaluate two limits on validation data before accepting a metric or selecting a candidate.

- A candidate may trail the logistic baseline by at most `baseline_gap_ceiling` in the selected metric. Lower ECE and higher AUC or recall are better.
- A candidate's mean instance inspection units may be at most `audit_cost_multiple_ceiling` times those of the cheapest round-trip-confirmed candidate.

The agent chooses from metrics with eligible candidates. Selection takes place within the eligible candidates for that metric. When no allowed metric has an eligible candidate, the workflow applies the Level 1 rule. The frozen record includes exclusions, validation audit costs, the applied policy, and the Level 1 selection from the same experiments.

For Levels 2 and 3, copy `autonomy_policy.json`, set `level` to `2` or `3`, and pass the copy with `--autonomy-policy`. Use `allowed_metrics` to define the permitted objectives. Level 3's `tolerance_ceiling` bounds the model's choice. Static mode supports Level 1.

## Auditability evidence

Every run also produces evidence for a question enterprises ask about any model: how much work does it take to trust or check one prediction?

- **XGBoost reference comparison:** a fixed, untuned gradient-boosted baseline fit on the same data, for comparison only. It is never a candidate for selection and never saved. Every one of its trees contributes to every prediction, with no sparser subset of evidence to point to.
- **Pattern-overlap check:** the chosen model's own mined patterns are checked pairwise for shared coverage and opposing effects, the same style of check used in published research on auditing rule-based models. This surfaces real overlap when it exists, rather than assuming a pattern-based model is overlap-free by construction.
- **Direct RPTE evidence:** The demonstration fits a reference RPTE model and verifies save and reload before reporting overlap between leaves and direct terms.
- **Source reuse across trees:** The report measures how many raw features appear in multiple trees. RPTE reserves raw features for the first tree that uses them. The XGBoost baseline provides a reference for this measure.

Add `--explain` to any run for a plain-English summary of this evidence alongside the standard metrics; add `--verbose` to see each experiment decision as it happens. Both only add printed output and change no result, selection or saved file.

## Quick start

Use Python 3.12 or 3.13: `hugiml-core` 1.1.24 itself supports 3.9 through 3.13, but the XGBoost 3.4.1 baseline requires Python 3.12 or later. Linux x86-64 uses the CPU-only wheel. Other platforms use the standard package. Run the commands below from the branch root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python agent.py
```

On Windows PowerShell, activate the environment using `.\.venv\Scripts\Activate.ps1` instead.

Run with a plain-English summary:

```bash
python agent.py --out runs-churn --explain
```

### Optional local LLM integration

Install [Ollama](https://ollama.com/) and ensure its local service is running:

```bash
ollama pull qwen2.5:3b
python agent.py --mode ollama --model qwen2.5:3b --out runs-ollama
```

The bundled `autonomy_policy.json` selects Level 1. To try Level 2 or 3 with Ollama, copy the policy, set `"level"` to `2` or `3` in the copy, and pass that copy with `--autonomy-policy`. Use a fresh `--out` directory for each run. The examples below show all three levels.

### Compare selection policies on the same candidates

Use `--experiment` repeatedly to fit a fixed portfolio. Omit it for autonomous experiment search. The following Bash commands keep the split and portfolio fixed, give Level 2 a retention-recall objective, and give Level 3 a calibration objective with control over tolerance and tie-breaking.

```bash
echo '{"level":2,"allowed_metrics":["recall"]}' > level2.json
echo '{"level":3,"allowed_metrics":["ece"]}' > level3.json
common=(
  --seed 42
  --experiment L1_k50_g4_lr
  --experiment L2_k100_g4_lr
  --experiment L2_k100_g6_lr
  --experiment L2_k50_g4_lr_vs_rpte
)
python agent.py "${common[@]}" --out runs-level1 --explain
python agent.py "${common[@]}" --out runs-level2 --mode ollama --model qwen2.5:7b-instruct --autonomy-policy level2.json --explain
python agent.py "${common[@]}" --out runs-level3 --mode ollama --model qwen2.5:7b-instruct --autonomy-policy level3.json --explain
```

One run with `qwen2.5:7b-instruct` yielded the following validation results. Local model responses can vary.

| Level | Selected configuration | Patterns | AUC | Recall | ECE | Mean audit units |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `L1_k50_g4_lr` | 28 | 0.7862 | 0.6352 | 0.0582 | 3.29 |
| 2 | `L2_k100_g4_lr` | 100 | 0.7816 | 0.7107 | 0.0557 | 5.23 |
| 3 | `L2_k100_g6_lr` | 100 | 0.7807 | 0.6981 | 0.0490 | 5.04 |

Level 3 selected `best_metric` with a 0.005 tolerance. Applying Level 2's fixed tolerance and compactness tie-break to ECE on this same portfolio would select the 28-pattern model. The validation audit-cost limit excluded the 42.17-unit RPTE candidate from calibration selection.

## Analytical deliverables

Each completed run produces a fitted predictive model, candidate evaluation metrics, extracted rules and coefficients, subgroup performance, auditability evidence against a reference baseline, a treatment-effect estimate for the retention offer, an experiment trace, a model card, an audit manifest and a human-readable analytical report.

Model configurations and decision thresholds are selected using validation data before final-test evaluation. The LLM, when enabled, selects only from permitted experiment actions rather than executing arbitrary generated code. At Levels 2 and 3, the agent also proposes a selection policy within the eligible validation portfolio.

Review `validation.json` for candidate results, `frozen_selection.json` for the model-selection record, and `results.json` and `report.md` for final evaluation. Run the local test suite with:

```bash
python -m unittest discover -s tests -q
```

## Enterprise evaluation and extension

The reference implementation is intentionally small and extensible. Enterprises can adapt its analytical calls to their own datasets, agent frameworks, model-selection objectives, causal designs and governance policies while retaining HUGIML-Core as the statistical engine.

The demonstration uses a reproducible synthetic dataset. It illustrates analytical integration rather than establishes predictive superiority, causal validity on observational data, regulatory compliance or production readiness. Optional live LLM behavior depends on the selected local model and runtime. No deployment is approved by this POC.

## Resources

- [HUGIML-Core source repository](https://github.com/srikumar2050/hugiml-core)
- [HUGIML-Core on PyPI](https://pypi.org/project/hugiml-core/)
- [Research foundation - Interpretable Classifier Models for Decision Support Using High Utility Gain Patterns](https://doi.org/10.1109/ACCESS.2024.3455563)

## License

[Apache License 2.0](LICENSE). This branch is a reference implementation for research, technology evaluation and enterprise experimentation, not a production agent orchestration framework.
