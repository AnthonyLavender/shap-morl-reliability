from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from environment import WEIGHT_REGIMES


SURROGATE_METADATA_PATH = Path("models/random_forest_surrogate_metadata.json")

GLOBAL_SHAP_IMPORTANCE_PATH = Path("results/global_shap_importance.csv")
LOCAL_SHAP_VALUES_PATH = Path("results/local_shap_values.csv")

GLOBAL_STABILITY_METRICS_PATH = Path("results/global_stability_metrics.csv")
LOCAL_STABILITY_METRICS_PATH = Path("results/local_stability_metrics.csv")
STABILITY_COMPARISON_SUMMARY_PATH = Path("results/stability_comparison_summary.csv")


TOP_K_VALUES = [3, 5, 10]


def load_feature_columns() -> list[str]:
    """Load surrogate feature column order."""

    if not SURROGATE_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {SURROGATE_METADATA_PATH}. "
            "Run src/train_surrogate.py first."
        )

    with open(SURROGATE_METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return metadata["feature_columns"]


def safe_spearman(
    values_a: np.ndarray,
    values_b: np.ndarray,
) -> float:
    """Compute Spearman correlation, returning NaN for invalid constant cases."""

    if np.allclose(values_a, values_a[0]) or np.allclose(values_b, values_b[0]):
        return np.nan

    correlation, _ = spearmanr(values_a, values_b)

    return float(correlation)


def top_k_overlap(
    values_a: np.ndarray,
    values_b: np.ndarray,
    feature_names: list[str],
    k: int,
) -> float:
    """Compute top-k feature overlap."""

    k = min(k, len(feature_names))

    order_a = np.argsort(-values_a)
    order_b = np.argsort(-values_b)

    top_a = set(np.array(feature_names)[order_a[:k]])
    top_b = set(np.array(feature_names)[order_b[:k]])

    return len(top_a.intersection(top_b)) / k


def weight_distance(
    regime_a: str,
    regime_b: str,
) -> float:
    """Compute Euclidean distance between objective weight vectors."""

    weights_a = WEIGHT_REGIMES[regime_a]
    weights_b = WEIGHT_REGIMES[regime_b]

    return float(np.linalg.norm(weights_a - weights_b))


def evaluate_global_stability(
    global_importance_df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Evaluate pairwise global explanation stability across regimes."""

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
            "spearman_rank_correlation": safe_spearman(values_a, values_b),
        }

        for k in TOP_K_VALUES:
            record[f"top_{k}_overlap"] = top_k_overlap(
                values_a=values_a,
                values_b=values_b,
                feature_names=feature_columns,
                k=k,
            )

        records.append(record)

    return pd.DataFrame(records)


def evaluate_local_stability(
    local_shap_df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    Evaluate local explanation stability across fixed contexts.

    For each regime pair:
    - match rows by context_id
    - compare absolute SHAP vectors within each matched context
    - average metrics across contexts
    """

    shap_columns = [f"shap_{feature}" for feature in feature_columns]

    missing_columns = set(shap_columns) - set(local_shap_df.columns)

    if missing_columns:
        raise ValueError(f"Local SHAP file missing columns: {missing_columns}")

    regime_names = list(WEIGHT_REGIMES.keys())
    records = []

    for regime_a, regime_b in combinations(regime_names, 2):
        df_a = local_shap_df[local_shap_df["regime_name"] == regime_a][
            ["context_id"] + shap_columns
        ].copy()

        df_b = local_shap_df[local_shap_df["regime_name"] == regime_b][
            ["context_id"] + shap_columns
        ].copy()

        merged = df_a.merge(
            df_b,
            on="context_id",
            suffixes=("_a", "_b"),
        )

        spearman_values = []
        top_k_values = {k: [] for k in TOP_K_VALUES}

        for _, row in merged.iterrows():
            values_a = np.array(
                [abs(row[f"{column}_a"]) for column in shap_columns],
                dtype=float,
            )

            values_b = np.array(
                [abs(row[f"{column}_b"]) for column in shap_columns],
                dtype=float,
            )

            spearman_values.append(
                safe_spearman(values_a, values_b)
            )

            for k in TOP_K_VALUES:
                top_k_values[k].append(
                    top_k_overlap(
                        values_a=values_a,
                        values_b=values_b,
                        feature_names=feature_columns,
                        k=k,
                    )
                )

        record = {
            "regime_a": regime_a,
            "regime_b": regime_b,
            "weight_distance": weight_distance(regime_a, regime_b),
            "n_matched_contexts": len(merged),
            "spearman_rank_correlation_mean": float(np.nanmean(spearman_values)),
            "spearman_rank_correlation_std": float(np.nanstd(spearman_values)),
        }

        for k in TOP_K_VALUES:
            record[f"top_{k}_overlap_mean"] = float(np.nanmean(top_k_values[k]))
            record[f"top_{k}_overlap_std"] = float(np.nanstd(top_k_values[k]))

        records.append(record)

    return pd.DataFrame(records)


def create_stability_comparison_summary(
    global_stability_df: pd.DataFrame,
    local_stability_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create a compact global-vs-local comparison summary."""

    summary_records = []

    summary_records.append(
        {
            "level": "global",
            "mean_spearman": global_stability_df["spearman_rank_correlation"].mean(),
            "mean_top_3_overlap": global_stability_df["top_3_overlap"].mean(),
            "mean_top_5_overlap": global_stability_df["top_5_overlap"].mean(),
            "mean_top_10_overlap": global_stability_df["top_10_overlap"].mean(),
        }
    )

    summary_records.append(
        {
            "level": "local",
            "mean_spearman": local_stability_df[
                "spearman_rank_correlation_mean"
            ].mean(),
            "mean_top_3_overlap": local_stability_df[
                "top_3_overlap_mean"
            ].mean(),
            "mean_top_5_overlap": local_stability_df[
                "top_5_overlap_mean"
            ].mean(),
            "mean_top_10_overlap": local_stability_df[
                "top_10_overlap_mean"
            ].mean(),
        }
    )

    return pd.DataFrame(summary_records)


def run_stability_evaluation() -> None:
    """Run global and local SHAP stability evaluation."""

    feature_columns = load_feature_columns()

    if not GLOBAL_SHAP_IMPORTANCE_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {GLOBAL_SHAP_IMPORTANCE_PATH}. "
            "Run src/generate_shap_explanations.py first."
        )

    if not LOCAL_SHAP_VALUES_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {LOCAL_SHAP_VALUES_PATH}. "
            "Run src/generate_shap_explanations.py first."
        )

    global_importance_df = pd.read_csv(GLOBAL_SHAP_IMPORTANCE_PATH)
    local_shap_df = pd.read_csv(LOCAL_SHAP_VALUES_PATH)

    print("Evaluating global explanation stability...")
    global_stability_df = evaluate_global_stability(
        global_importance_df=global_importance_df,
        feature_columns=feature_columns,
    )

    print("Evaluating local explanation stability...")
    local_stability_df = evaluate_local_stability(
        local_shap_df=local_shap_df,
        feature_columns=feature_columns,
    )

    comparison_summary_df = create_stability_comparison_summary(
        global_stability_df=global_stability_df,
        local_stability_df=local_stability_df,
    )

    global_stability_df.to_csv(GLOBAL_STABILITY_METRICS_PATH, index=False)
    local_stability_df.to_csv(LOCAL_STABILITY_METRICS_PATH, index=False)
    comparison_summary_df.to_csv(STABILITY_COMPARISON_SUMMARY_PATH, index=False)

    print()
    print(f"Saved global stability metrics to: {GLOBAL_STABILITY_METRICS_PATH}")
    print(f"Saved local stability metrics to: {LOCAL_STABILITY_METRICS_PATH}")
    print(f"Saved stability comparison summary to: {STABILITY_COMPARISON_SUMMARY_PATH}")

    print()
    print("Global stability metrics:")
    print(global_stability_df)

    print()
    print("Local stability metrics:")
    print(local_stability_df)

    print()
    print("Global vs local comparison:")
    print(comparison_summary_df)

    print()
    print("Note: top-10 overlap is expected to be high because the state has 10 features.")


if __name__ == "__main__":
    run_stability_evaluation()