from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from environment import WEIGHT_REGIMES


FIGURES_DIR = Path("figures")
SUMMARY_OUTPUT_PATH = Path("results/paper_results_summary.txt")

POLICY_BEHAVIOR_SUMMARY_PATH = Path("results/policy_behavior_summary.csv")
POLICY_TRADEOFF_DISTRIBUTION_PATH = Path("results/policy_tradeoff_distribution.csv")
SURROGATE_FIDELITY_METRICS_PATH = Path("results/surrogate_fidelity_metrics.csv")
GLOBAL_STABILITY_METRICS_PATH = Path("results/global_stability_metrics.csv")
LOCAL_STABILITY_METRICS_PATH = Path("results/local_stability_metrics.csv")
STABILITY_COMPARISON_SUMMARY_PATH = Path("results/stability_comparison_summary.csv")


def load_required_csv(path: Path) -> pd.DataFrame:
    """Load a required result CSV."""

    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    return pd.read_csv(path)


def save_reward_profile_plot(
    behavior_df: pd.DataFrame,
) -> None:
    """Plot reward component totals by regime."""

    plot_df = behavior_df.set_index("regime_name")[
        [
            "reward_cost_total",
            "reward_nutrition_total",
            "reward_waste_total",
        ]
    ]

    ax = plot_df.plot(kind="bar", figsize=(12, 6))

    ax.set_title("Policy Reward Profiles by Weight Regime")
    ax.set_xlabel("Weight Regime")
    ax.set_ylabel("Total Reward Component")
    ax.legend(title="Reward Component")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    output_path = FIGURES_DIR / "reward_profiles_by_regime.png"
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_meal_property_plot(
    behavior_df: pd.DataFrame,
) -> None:
    """Plot mean selected meal properties by regime."""

    plot_df = behavior_df.set_index("regime_name")[
        [
            "mean_meal_cost",
            "mean_nutrition_score",
            "mean_waste_score",
        ]
    ]

    ax = plot_df.plot(kind="bar", figsize=(12, 6))

    ax.set_title("Mean Selected Meal Properties by Weight Regime")
    ax.set_xlabel("Weight Regime")
    ax.set_ylabel("Mean Value")
    ax.legend(title="Meal Property")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    output_path = FIGURES_DIR / "mean_meal_properties_by_regime.png"
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_tradeoff_distribution_plot(
    tradeoff_df: pd.DataFrame,
) -> None:
    """Plot selected trade-off type proportions by regime."""

    proportion_columns = [
        column
        for column in tradeoff_df.columns
        if column.startswith("prop_")
    ]

    plot_df = tradeoff_df.set_index("regime_name")[proportion_columns]
    plot_df.columns = [
        column.replace("prop_", "")
        for column in plot_df.columns
    ]

    ax = plot_df.plot(kind="bar", stacked=True, figsize=(12, 6))

    ax.set_title("Selected Meal Trade-Off Type Distribution by Regime")
    ax.set_xlabel("Weight Regime")
    ax.set_ylabel("Proportion of Selected Meals")
    ax.legend(title="Trade-Off Type", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    output_path = FIGURES_DIR / "tradeoff_distribution_by_regime.png"
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_fidelity_plot(
    fidelity_df: pd.DataFrame,
) -> None:
    """Plot test fidelity metrics by regime."""

    test_df = fidelity_df[
        fidelity_df["scope"].str.startswith("test_")
    ].copy()

    test_df = test_df[test_df["scope"] != "test_overall"].copy()

    test_df["regime_name"] = test_df["scope"].str.replace(
        "test_",
        "",
        regex=False,
    )

    plot_df = test_df.set_index("regime_name")[
        [
            "top1_accuracy",
            "macro_f1",
        ]
    ]

    ax = plot_df.plot(kind="bar", figsize=(12, 6))

    ax.set_title("Surrogate Fidelity by Weight Regime")
    ax.set_xlabel("Weight Regime")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Metric")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    output_path = FIGURES_DIR / "surrogate_fidelity_by_regime.png"
    plt.savefig(output_path, dpi=300)
    plt.close()


def build_pairwise_matrix(
    pairwise_df: pd.DataFrame,
    value_column: str,
) -> pd.DataFrame:
    """Convert pairwise regime metrics into a symmetric matrix."""

    regime_names = list(WEIGHT_REGIMES.keys())

    matrix = pd.DataFrame(
        np.eye(len(regime_names)),
        index=regime_names,
        columns=regime_names,
    )

    for _, row in pairwise_df.iterrows():
        regime_a = row["regime_a"]
        regime_b = row["regime_b"]
        value = row[value_column]

        matrix.loc[regime_a, regime_b] = value
        matrix.loc[regime_b, regime_a] = value

    return matrix


def save_heatmap(
    matrix: pd.DataFrame,
    title: str,
    output_path: Path,
) -> None:
    """Save a simple heatmap from a square dataframe."""

    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(matrix.to_numpy(dtype=float))

    ax.set_title(title)
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(matrix.index)

    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            ax.text(
                j,
                i,
                f"{matrix.iloc[i, j]:.2f}",
                ha="center",
                va="center",
            )

    fig.colorbar(image, ax=ax)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_stability_heatmaps(
    global_stability_df: pd.DataFrame,
    local_stability_df: pd.DataFrame,
) -> None:
    """Save global and local Spearman stability heatmaps."""

    global_matrix = build_pairwise_matrix(
        pairwise_df=global_stability_df,
        value_column="spearman_rank_correlation",
    )

    local_matrix = build_pairwise_matrix(
        pairwise_df=local_stability_df,
        value_column="spearman_rank_correlation_mean",
    )

    save_heatmap(
        matrix=global_matrix,
        title="Global SHAP Stability: Spearman Rank Correlation",
        output_path=FIGURES_DIR / "global_spearman_stability_heatmap.png",
    )

    save_heatmap(
        matrix=local_matrix,
        title="Local SHAP Stability: Mean Spearman Rank Correlation",
        output_path=FIGURES_DIR / "local_spearman_stability_heatmap.png",
    )


def save_global_vs_local_plot(
    comparison_df: pd.DataFrame,
) -> None:
    """Plot compact global-vs-local stability comparison."""

    plot_df = comparison_df.set_index("level")[
        [
            "mean_spearman",
            "mean_top_3_overlap",
            "mean_top_5_overlap",
            "mean_top_10_overlap",
        ]
    ]

    ax = plot_df.plot(kind="bar", figsize=(10, 6))

    ax.set_title("Global vs Local Explanation Stability")
    ax.set_xlabel("Explanation Level")
    ax.set_ylabel("Mean Stability Score")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Metric")
    plt.xticks(rotation=0)
    plt.tight_layout()

    output_path = FIGURES_DIR / "global_vs_local_stability.png"
    plt.savefig(output_path, dpi=300)
    plt.close()


def write_summary_text(
    behavior_df: pd.DataFrame,
    fidelity_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
) -> None:
    """Write a concise text summary for paper drafting."""

    test_overall = fidelity_df[
        fidelity_df["scope"] == "test_overall"
    ].iloc[0]

    strong_cost = behavior_df[
        behavior_df["regime_name"] == "strong_cost"
    ].iloc[0]

    strong_nutrition = behavior_df[
        behavior_df["regime_name"] == "strong_nutrition"
    ].iloc[0]

    strong_waste = behavior_df[
        behavior_df["regime_name"] == "strong_waste"
    ].iloc[0]

    global_summary = comparison_df[
        comparison_df["level"] == "global"
    ].iloc[0]

    local_summary = comparison_df[
        comparison_df["level"] == "local"
    ].iloc[0]

    lines = [
        "Paper Results Summary",
        "=====================",
        "",
        "Policy behaviour:",
        f"- strong_cost mean meal cost: {strong_cost['mean_meal_cost']:.3f}",
        f"- strong_nutrition mean nutrition score: {strong_nutrition['mean_nutrition_score']:.3f}",
        f"- strong_waste mean waste score: {strong_waste['mean_waste_score']:.3f}",
        "",
        "Surrogate fidelity:",
        f"- test top-1 accuracy: {test_overall['top1_accuracy']:.4f}",
        f"- test macro-F1: {test_overall['macro_f1']:.4f}",
        "",
        "Explanation stability:",
        f"- global mean Spearman: {global_summary['mean_spearman']:.4f}",
        f"- local mean Spearman: {local_summary['mean_spearman']:.4f}",
        f"- global mean top-3 overlap: {global_summary['mean_top_3_overlap']:.4f}",
        f"- local mean top-3 overlap: {local_summary['mean_top_3_overlap']:.4f}",
        "",
        "Methodological note:",
        "- Local stability was computed using fixed context_id matches across regimes.",
        "- Top-10 overlap is expected to be high because the state has 10 features.",
    ]

    SUMMARY_OUTPUT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def run_results_output_creation() -> None:
    """Create final result plots and summary text."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    behavior_df = load_required_csv(POLICY_BEHAVIOR_SUMMARY_PATH)
    tradeoff_df = load_required_csv(POLICY_TRADEOFF_DISTRIBUTION_PATH)
    fidelity_df = load_required_csv(SURROGATE_FIDELITY_METRICS_PATH)
    global_stability_df = load_required_csv(GLOBAL_STABILITY_METRICS_PATH)
    local_stability_df = load_required_csv(LOCAL_STABILITY_METRICS_PATH)
    comparison_df = load_required_csv(STABILITY_COMPARISON_SUMMARY_PATH)

    save_reward_profile_plot(behavior_df)
    save_meal_property_plot(behavior_df)
    save_tradeoff_distribution_plot(tradeoff_df)
    save_fidelity_plot(fidelity_df)
    save_stability_heatmaps(global_stability_df, local_stability_df)
    save_global_vs_local_plot(comparison_df)

    write_summary_text(
        behavior_df=behavior_df,
        fidelity_df=fidelity_df,
        comparison_df=comparison_df,
    )

    print("Saved figures to:", FIGURES_DIR)
    print("Saved paper summary to:", SUMMARY_OUTPUT_PATH)
    print()
    print("Block 9 complete.")


if __name__ == "__main__":
    run_results_output_creation()