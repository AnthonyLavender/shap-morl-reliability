"""
Extra analysis for the MSc XAI MORL-SHAP paper.

Purpose:
1. Compute policy drift across objective-weight regimes using matched context_id rows.
2. Compare policy drift with global/local SHAP explanation stability.
3. Recompute SHAP stability after excluding structural meal-slot features
   (state_is_breakfast, state_is_lunch, state_is_dinner).

Run from the project root after the existing pipeline has produced:
- results/policy_query_dataset.csv
- results/global_shap_importance.csv
- results/local_shap_values.csv
- results/global_stability_metrics.csv
- results/local_stability_metrics.csv
- models/random_forest_surrogate_metadata.json
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr

from environment import WEIGHT_REGIMES


RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
MODELS_DIR = Path("models")

POLICY_QUERY_DATASET_PATH = RESULTS_DIR / "policy_query_dataset.csv"
GLOBAL_SHAP_IMPORTANCE_PATH = RESULTS_DIR / "global_shap_importance.csv"
LOCAL_SHAP_VALUES_PATH = RESULTS_DIR / "local_shap_values.csv"
GLOBAL_STABILITY_METRICS_PATH = RESULTS_DIR / "global_stability_metrics.csv"
LOCAL_STABILITY_METRICS_PATH = RESULTS_DIR / "local_stability_metrics.csv"
SURROGATE_METADATA_PATH = MODELS_DIR / "random_forest_surrogate_metadata.json"

POLICY_DRIFT_METRICS_PATH = RESULTS_DIR / "policy_drift_metrics.csv"
POLICY_ACTION_AGREEMENT_MATRIX_PATH = RESULTS_DIR / "policy_action_agreement_matrix.csv"
POLICY_JS_DISTANCE_MATRIX_PATH = RESULTS_DIR / "policy_js_distance_matrix.csv"
POLICY_EXPLANATION_COMPARISON_PATH = RESULTS_DIR / "policy_explanation_drift_comparison.csv"

GLOBAL_STABILITY_NO_SLOT_PATH = RESULTS_DIR / "global_stability_metrics_no_slot_features.csv"
LOCAL_STABILITY_NO_SLOT_PATH = RESULTS_DIR / "local_stability_metrics_no_slot_features.csv"
STABILITY_SUMMARY_NO_SLOT_PATH = RESULTS_DIR / "stability_comparison_summary_no_slot_features.csv"

SLOT_FEATURES = {
    "state_is_breakfast",
    "state_is_lunch",
    "state_is_dinner",
}

TOP_K_VALUES = [3, 5, 10]


def load_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def load_feature_columns() -> list[str]:
    if not SURROGATE_METADATA_PATH.exists():
        raise FileNotFoundError(f"Missing required metadata file: {SURROGATE_METADATA_PATH}")

    with open(SURROGATE_METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return list(metadata["feature_columns"])


def safe_spearman(values_a: np.ndarray, values_b: np.ndarray) -> float:
    if len(values_a) < 2 or len(values_b) < 2:
        return np.nan
    if np.allclose(values_a, values_a[0]) or np.allclose(values_b, values_b[0]):
        return np.nan
    corr, _ = spearmanr(values_a, values_b)
    return float(corr)


def top_k_overlap(
    values_a: np.ndarray,
    values_b: np.ndarray,
    feature_names: list[str],
    k: int,
) -> float:
    k = min(k, len(feature_names))
    order_a = np.argsort(-values_a)
    order_b = np.argsort(-values_b)
    top_a = set(np.array(feature_names)[order_a[:k]])
    top_b = set(np.array(feature_names)[order_b[:k]])
    return len(top_a.intersection(top_b)) / k


def weight_distance(regime_a: str, regime_b: str) -> float:
    return float(np.linalg.norm(WEIGHT_REGIMES[regime_a] - WEIGHT_REGIMES[regime_b]))


def build_pairwise_matrix(
    pairwise_df: pd.DataFrame,
    value_column: str,
    diagonal_value: float,
) -> pd.DataFrame:
    regime_names = list(WEIGHT_REGIMES.keys())
    matrix = pd.DataFrame(
        diagonal_value,
        index=regime_names,
        columns=regime_names,
        dtype=float,
    )

    for _, row in pairwise_df.iterrows():
        a = row["regime_a"]
        b = row["regime_b"]
        value = float(row[value_column])
        matrix.loc[a, b] = value
        matrix.loc[b, a] = value

    return matrix


def save_heatmap(matrix: pd.DataFrame, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(matrix.to_numpy(dtype=float))

    ax.set_title(title)
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right")
    ax.set_yticklabels(matrix.index)

    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center")

    fig.colorbar(image, ax=ax)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def compute_action_distribution_js_distance(actions_a: pd.Series, actions_b: pd.Series) -> float:
    all_actions = sorted(set(actions_a.astype(int)).union(set(actions_b.astype(int))))

    counts_a = actions_a.astype(int).value_counts().reindex(all_actions, fill_value=0).to_numpy(dtype=float)
    counts_b = actions_b.astype(int).value_counts().reindex(all_actions, fill_value=0).to_numpy(dtype=float)

    probs_a = counts_a / counts_a.sum()
    probs_b = counts_b / counts_b.sum()

    return float(jensenshannon(probs_a, probs_b, base=2.0))


def compute_policy_drift(policy_df: pd.DataFrame) -> pd.DataFrame:
    required = {"context_id", "regime_name", "policy_action"}
    missing = required - set(policy_df.columns)
    if missing:
        raise ValueError(f"Policy query dataset missing columns: {missing}")

    records = []
    regime_names = list(WEIGHT_REGIMES.keys())

    for regime_a, regime_b in combinations(regime_names, 2):
        df_a = policy_df[policy_df["regime_name"] == regime_a][["context_id", "policy_action"]]
        df_b = policy_df[policy_df["regime_name"] == regime_b][["context_id", "policy_action"]]

        merged = df_a.merge(df_b, on="context_id", suffixes=("_a", "_b"))
        if merged.empty:
            raise ValueError(f"No matched contexts for {regime_a} vs {regime_b}")

        action_agreement = float((merged["policy_action_a"] == merged["policy_action_b"]).mean())
        switch_rate = 1.0 - action_agreement
        js_distance = compute_action_distribution_js_distance(
            merged["policy_action_a"],
            merged["policy_action_b"],
        )

        records.append(
            {
                "regime_a": regime_a,
                "regime_b": regime_b,
                "weight_distance": weight_distance(regime_a, regime_b),
                "n_matched_contexts": len(merged),
                "policy_action_agreement": action_agreement,
                "policy_action_switch_rate": switch_rate,
                "policy_action_distribution_js_distance": js_distance,
            }
        )

    return pd.DataFrame(records)


def evaluate_global_stability_for_features(
    global_importance_df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    wide_df = global_importance_df.pivot(
        index="regime_name",
        columns="feature",
        values="mean_abs_shap",
    )

    records = []
    regime_names = list(WEIGHT_REGIMES.keys())

    for regime_a, regime_b in combinations(regime_names, 2):
        values_a = wide_df.loc[regime_a, feature_columns].to_numpy(dtype=float)
        values_b = wide_df.loc[regime_b, feature_columns].to_numpy(dtype=float)

        record = {
            "regime_a": regime_a,
            "regime_b": regime_b,
            "weight_distance": weight_distance(regime_a, regime_b),
            "n_features": len(feature_columns),
            "spearman_rank_correlation": safe_spearman(values_a, values_b),
        }

        for k in TOP_K_VALUES:
            if k <= len(feature_columns):
                record[f"top_{k}_overlap"] = top_k_overlap(values_a, values_b, feature_columns, k)

        records.append(record)

    return pd.DataFrame(records)


def evaluate_local_stability_for_features(
    local_shap_df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    shap_columns = [f"shap_{feature}" for feature in feature_columns]
    missing = set(shap_columns) - set(local_shap_df.columns)
    if missing:
        raise ValueError(f"Local SHAP file missing columns: {missing}")

    records = []
    regime_names = list(WEIGHT_REGIMES.keys())

    for regime_a, regime_b in combinations(regime_names, 2):
        df_a = local_shap_df[local_shap_df["regime_name"] == regime_a][["context_id"] + shap_columns]
        df_b = local_shap_df[local_shap_df["regime_name"] == regime_b][["context_id"] + shap_columns]
        merged = df_a.merge(df_b, on="context_id", suffixes=("_a", "_b"))

        spearman_values = []
        top_k_values = {k: [] for k in TOP_K_VALUES}

        for _, row in merged.iterrows():
            values_a = np.array([abs(row[f"{col}_a"]) for col in shap_columns], dtype=float)
            values_b = np.array([abs(row[f"{col}_b"]) for col in shap_columns], dtype=float)

            spearman_values.append(safe_spearman(values_a, values_b))
            for k in TOP_K_VALUES:
                if k <= len(feature_columns):
                    top_k_values[k].append(top_k_overlap(values_a, values_b, feature_columns, k))

        record = {
            "regime_a": regime_a,
            "regime_b": regime_b,
            "weight_distance": weight_distance(regime_a, regime_b),
            "n_matched_contexts": len(merged),
            "n_features": len(feature_columns),
            "spearman_rank_correlation_mean": float(np.nanmean(spearman_values)),
            "spearman_rank_correlation_std": float(np.nanstd(spearman_values)),
        }

        for k in TOP_K_VALUES:
            if k <= len(feature_columns):
                record[f"top_{k}_overlap_mean"] = float(np.nanmean(top_k_values[k]))
                record[f"top_{k}_overlap_std"] = float(np.nanstd(top_k_values[k]))

        records.append(record)

    return pd.DataFrame(records)


def mean_or_nan(df: pd.DataFrame, column: str) -> float:
    return float(df[column].mean()) if column in df.columns else np.nan


def create_stability_summary(global_df: pd.DataFrame, local_df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "level": "global_no_slot_features",
                "mean_spearman": float(global_df["spearman_rank_correlation"].mean()),
                "mean_top_3_overlap": mean_or_nan(global_df, "top_3_overlap"),
                "mean_top_5_overlap": mean_or_nan(global_df, "top_5_overlap"),
                "mean_top_10_overlap": mean_or_nan(global_df, "top_10_overlap"),
                "n_features": int(global_df["n_features"].iloc[0]),
            },
            {
                "level": "local_no_slot_features",
                "mean_spearman": float(local_df["spearman_rank_correlation_mean"].mean()),
                "mean_top_3_overlap": mean_or_nan(local_df, "top_3_overlap_mean"),
                "mean_top_5_overlap": mean_or_nan(local_df, "top_5_overlap_mean"),
                "mean_top_10_overlap": mean_or_nan(local_df, "top_10_overlap_mean"),
                "n_features": int(local_df["n_features"].iloc[0]),
            },
        ]
    )


def merge_policy_and_explanation_metrics(
    policy_drift_df: pd.DataFrame,
    global_stability_df: pd.DataFrame,
    local_stability_df: pd.DataFrame,
) -> pd.DataFrame:
    global_cols = [
        "regime_a",
        "regime_b",
        "spearman_rank_correlation",
        "top_3_overlap",
        "top_5_overlap",
        "top_10_overlap",
    ]
    local_cols = [
        "regime_a",
        "regime_b",
        "spearman_rank_correlation_mean",
        "top_3_overlap_mean",
        "top_5_overlap_mean",
        "top_10_overlap_mean",
    ]

    merged = policy_drift_df.merge(
        global_stability_df[global_cols],
        on=["regime_a", "regime_b"],
        how="left",
    ).rename(
        columns={
            "spearman_rank_correlation": "global_shap_spearman",
            "top_3_overlap": "global_top_3_overlap",
            "top_5_overlap": "global_top_5_overlap",
            "top_10_overlap": "global_top_10_overlap",
        }
    )

    merged = merged.merge(
        local_stability_df[local_cols],
        on=["regime_a", "regime_b"],
        how="left",
    ).rename(
        columns={
            "spearman_rank_correlation_mean": "local_shap_spearman_mean",
            "top_3_overlap_mean": "local_top_3_overlap_mean",
            "top_5_overlap_mean": "local_top_5_overlap_mean",
            "top_10_overlap_mean": "local_top_10_overlap_mean",
        }
    )

    return merged


def save_policy_vs_explanation_scatter(comparison_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        comparison_df["policy_action_switch_rate"],
        comparison_df["global_shap_spearman"],
    )
    ax.set_title("Policy Drift vs Global SHAP Stability")
    ax.set_xlabel("Policy action switch rate")
    ax.set_ylabel("Global SHAP Spearman correlation")
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "policy_drift_vs_global_shap_stability.png", dpi=300)
    plt.close()


def run_extra_analysis() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    feature_columns = load_feature_columns()
    no_slot_feature_columns = [feature for feature in feature_columns if feature not in SLOT_FEATURES]

    print(f"Full feature count: {len(feature_columns)}")
    print(f"No-slot feature count: {len(no_slot_feature_columns)}")
    print(f"Removed slot features: {sorted(SLOT_FEATURES.intersection(feature_columns))}")

    policy_df = load_required_csv(POLICY_QUERY_DATASET_PATH)
    global_importance_df = load_required_csv(GLOBAL_SHAP_IMPORTANCE_PATH)
    local_shap_df = load_required_csv(LOCAL_SHAP_VALUES_PATH)
    global_stability_df = load_required_csv(GLOBAL_STABILITY_METRICS_PATH)
    local_stability_df = load_required_csv(LOCAL_STABILITY_METRICS_PATH)

    print("Computing policy drift metrics...")
    policy_drift_df = compute_policy_drift(policy_df)
    policy_drift_df.to_csv(POLICY_DRIFT_METRICS_PATH, index=False)

    action_agreement_matrix = build_pairwise_matrix(
        policy_drift_df,
        value_column="policy_action_agreement",
        diagonal_value=1.0,
    )
    js_distance_matrix = build_pairwise_matrix(
        policy_drift_df,
        value_column="policy_action_distribution_js_distance",
        diagonal_value=0.0,
    )

    action_agreement_matrix.to_csv(POLICY_ACTION_AGREEMENT_MATRIX_PATH)
    js_distance_matrix.to_csv(POLICY_JS_DISTANCE_MATRIX_PATH)

    save_heatmap(
        action_agreement_matrix,
        "Policy Action Agreement by Regime Pair",
        FIGURES_DIR / "policy_action_agreement_heatmap.png",
    )
    save_heatmap(
        js_distance_matrix,
        "Policy Action Distribution Distance by Regime Pair",
        FIGURES_DIR / "policy_action_distribution_js_distance_heatmap.png",
    )

    print("Merging policy drift with explanation stability...")
    comparison_df = merge_policy_and_explanation_metrics(
        policy_drift_df,
        global_stability_df,
        local_stability_df,
    )
    comparison_df.to_csv(POLICY_EXPLANATION_COMPARISON_PATH, index=False)
    save_policy_vs_explanation_scatter(comparison_df)

    print("Recomputing stability after removing meal-slot features...")
    global_no_slot_df = evaluate_global_stability_for_features(
        global_importance_df,
        no_slot_feature_columns,
    )
    local_no_slot_df = evaluate_local_stability_for_features(
        local_shap_df,
        no_slot_feature_columns,
    )
    no_slot_summary_df = create_stability_summary(global_no_slot_df, local_no_slot_df)

    global_no_slot_df.to_csv(GLOBAL_STABILITY_NO_SLOT_PATH, index=False)
    local_no_slot_df.to_csv(LOCAL_STABILITY_NO_SLOT_PATH, index=False)
    no_slot_summary_df.to_csv(STABILITY_SUMMARY_NO_SLOT_PATH, index=False)

    global_no_slot_matrix = build_pairwise_matrix(
        global_no_slot_df,
        value_column="spearman_rank_correlation",
        diagonal_value=1.0,
    )
    save_heatmap(
        global_no_slot_matrix,
        "Global SHAP Stability without Meal-Slot Features",
        FIGURES_DIR / "global_spearman_stability_no_slot_features_heatmap.png",
    )

    print("\nSaved extra analysis outputs:")
    for path in [
        POLICY_DRIFT_METRICS_PATH,
        POLICY_EXPLANATION_COMPARISON_PATH,
        GLOBAL_STABILITY_NO_SLOT_PATH,
        LOCAL_STABILITY_NO_SLOT_PATH,
        STABILITY_SUMMARY_NO_SLOT_PATH,
    ]:
        print(f"- {path}")

    print("\nPolicy drift preview:")
    print(policy_drift_df.head())

    print("\nPolicy/explanation comparison preview:")
    print(comparison_df.head())

    print("\nNo-slot stability summary:")
    print(no_slot_summary_df)


if __name__ == "__main__":
    run_extra_analysis()
