# Evaluating Surrogate-Based SHAP Reliability for Preference-Conditioned MORL

MSc Explainable AI project, University of Portsmouth. A Random Forest surrogate approximates the actions of a preference-conditioned DQN in a synthetic meal-planning task. TreeSHAP measures which features drive the surrogate's predictions. Global comparisons rank mean absolute attributions by regime. Local comparisons use matched decision contexts across regimes. The surrogate train/test split groups rows by context ID so a context stays in one split even when queried under multiple regimes.

## Findings

| Metric | Submitted result |
| --- | ---: |
| Surrogate top-1 agreement with the DQN | 0.771 |
| Surrogate macro F1 | 0.317 |
| Mean global Spearman correlation | 0.890 |
| Mean local Spearman correlation | 0.802 |
| Global correlation with meal-slot features omitted from the rankings | 0.860 |
| Local correlation with meal-slot features omitted from the rankings | 0.699 |

The drop after removing meal-slot features from the rankings was larger locally. The results describe attribution stability for a surrogate of one trained policy. The fidelity scores show how closely that surrogate mimics the policy and where that interpretation is limited.

![Global and local attribution stability compared](figures/global_vs_local_stability.png)

[Surrogate fidelity by regime](results/surrogate_fidelity_metrics.csv) · [Stability summary](results/stability_comparison_summary.csv) · [Meal-slot sensitivity](results/stability_comparison_summary_no_slot_features.csv)

## Recreate the result figures

From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. The commands below were checked with Python 3.12.

```sh
python -m pip install numpy pandas scipy matplotlib
python src/test_environment.py
python src/evaluate_stability.py
python src/create_results_outputs.py
```

These commands use the included meal catalogue, saved SHAP values and result tables. They regenerate the main stability summaries and figures. Additional analysis figures from the submission are in `figures/`. The original summary text refers to ten state features in its top-10 note. The saved model metadata records twelve features, so top-10 overlap compares ten out of twelve.

## Rerun the experiment

To train the DQN and surrogate and compute fresh SHAP values, install the full requirements and run the scripts in order:

```sh
python -m pip install -r requirements.txt
python src/train_dqn.py
python src/collect_policy_data.py
python src/train_surrogate.py
python src/generate_shap_explanations.py
python src/evaluate_stability.py
python src/evaluate_extra_analysis.py
python src/create_results_outputs.py
```

Use a separate checkout to keep the supplied results while running the pipeline. The rerun writes over summaries and figures. The meal catalogue is synthetic. Model checkpoints and large generated intermediates are created locally by the pipeline.
