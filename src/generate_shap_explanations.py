from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
import shap
from tqdm import tqdm


RANDOM_SEED = 42

SURROGATE_MODEL_PATH = Path("models/random_forest_surrogate.pkl")
SURROGATE_METADATA_PATH = Path("models/random_forest_surrogate_metadata.json")

SURROGATE_DATASET_WITH_SPLIT_PATH = Path("results/surrogate_dataset_with_split.csv")
FIXED_LOCAL_EVAL_BANK_PATH = Path("results/fixed_local_evaluation_bank.csv")

GLOBAL_SHAP_ROW_VALUES_PATH = Path("results/global_shap_row_values.csv")
GLOBAL_SHAP_IMPORTANCE_PATH = Path("results/global_shap_importance.csv")
LOCAL_SHAP_VALUES_PATH = Path("results/local_shap_values.csv")

# For smoke test, keep these small.
# For final run, you can increase them if runtime is acceptable.
GLOBAL_SHAP_MAX_ROWS_PER_REGIME = 1000
LOCAL_SHAP_MAX_CONTEXTS = 500


def load_surrogate_assets():
    """Load the trained surrogate model and metadata."""

    if not SURROGATE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {SURROGATE_MODEL_PATH}. "
            "Run src/train_surrogate.py first."
        )

    if not SURROGATE_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {SURROGATE_METADATA_PATH}. "
            "Run src/train_surrogate.py first."
        )

    with open(SURROGATE_MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(SURROGATE_METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    feature_columns = metadata["feature_columns"]

    return model, metadata, feature_columns


def validate_feature_columns(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    """Check that all SHAP input features are present."""

    missing_columns = set(feature_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing feature columns: {missing_columns}")


def sample_global_shap_rows(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Sample held-out test rows per regime for global SHAP.

    Global explanations are computed from test split rows only.
    """

    test_df = df[df["split"] == "test"].copy()

    sampled_parts = []

    for regime_name, regime_df in test_df.groupby("regime_name"):
        n_rows = min(len(regime_df), GLOBAL_SHAP_MAX_ROWS_PER_REGIME)

        sampled = regime_df.sample(
            n=n_rows,
            random_state=RANDOM_SEED,
        )

        sampled_parts.append(sampled)

    sampled_df = (
        pd.concat(sampled_parts, axis=0)
        .sort_values(["regime_name", "context_id"])
        .reset_index(drop=True)
    )

    return sampled_df


def sample_local_eval_rows(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Sample fixed local evaluation contexts.

    All regimes are retained for each selected context_id.
    """

    unique_context_ids = np.array(sorted(df["context_id"].unique()))

    rng = np.random.default_rng(RANDOM_SEED)

    if len(unique_context_ids) > LOCAL_SHAP_MAX_CONTEXTS:
        selected_context_ids = rng.choice(
            unique_context_ids,
            size=LOCAL_SHAP_MAX_CONTEXTS,
            replace=False,
        )
    else:
        selected_context_ids = unique_context_ids

    sampled_df = (
        df[df["context_id"].isin(selected_context_ids)]
        .sort_values(["context_id", "regime_name"])
        .reset_index(drop=True)
    )

    return sampled_df


def normalise_shap_output(
    raw_shap_values,
    n_samples: int,
    n_features: int,
    n_classes: int,
) -> np.ndarray:
    """
    Convert SHAP output to shape:
    n_samples × n_features × n_classes.

    SHAP returns different shapes depending on version/model type.
    This function makes the downstream logic consistent.
    """

    if isinstance(raw_shap_values, list):
        shap_array = np.stack(raw_shap_values, axis=-1)

    else:
        shap_array = np.asarray(raw_shap_values)

        if shap_array.ndim == 2:
            shap_array = shap_array[:, :, np.newaxis]

        elif shap_array.ndim == 3:
            if shap_array.shape == (n_samples, n_features, n_classes):
                pass

            elif shap_array.shape == (n_classes, n_samples, n_features):
                shap_array = np.transpose(shap_array, (1, 2, 0))

            elif shap_array.shape == (n_samples, n_classes, n_features):
                shap_array = np.transpose(shap_array, (0, 2, 1))

            else:
                raise ValueError(
                    "Unexpected SHAP array shape: "
                    f"{shap_array.shape}. Expected one of "
                    f"({n_samples}, {n_features}, {n_classes}), "
                    f"({n_classes}, {n_samples}, {n_features}), or "
                    f"({n_samples}, {n_classes}, {n_features})."
                )

        else:
            raise ValueError(f"Unexpected SHAP output dimensions: {shap_array.ndim}")

    return shap_array


def compute_selected_class_shap_values(
    model,
    explainer,
    X: np.ndarray,
    selected_actions: np.ndarray,
) -> np.ndarray:
    """
    Compute SHAP values for the selected predicted class/action.

    Returns:
    n_samples × n_features
    """

    raw_shap_values = explainer.shap_values(X)

    n_samples = X.shape[0]
    n_features = X.shape[1]
    n_classes = len(model.classes_)

    shap_array = normalise_shap_output(
        raw_shap_values=raw_shap_values,
        n_samples=n_samples,
        n_features=n_features,
        n_classes=n_classes,
    )

    class_to_index = {
        int(class_label): class_index
        for class_index, class_label in enumerate(model.classes_)
    }

    selected_class_indices = np.array(
        [class_to_index[int(action)] for action in selected_actions],
        dtype=np.int64,
    )

    selected_shap_values = shap_array[
        np.arange(n_samples),
        :,
        selected_class_indices,
    ]

    return selected_shap_values


def add_shap_columns(
    df: pd.DataFrame,
    shap_values: np.ndarray,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Add SHAP values to a dataframe using shap_<feature> columns."""

    df = df.copy()

    for feature_index, feature_name in enumerate(feature_columns):
        df[f"shap_{feature_name}"] = shap_values[:, feature_index]

    return df


def compute_global_shap_outputs(
    model,
    explainer,
    df: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute row-level global SHAP values and aggregate them per regime.

    Global importance = mean absolute SHAP per regime.
    """

    sampled_df = sample_global_shap_rows(df)

    X = sampled_df[feature_columns].to_numpy(dtype=np.float32)
    sampled_df["surrogate_prediction"] = model.predict(X).astype(int)

    selected_actions = sampled_df["surrogate_prediction"].to_numpy(dtype=np.int64)

    shap_values = compute_selected_class_shap_values(
        model=model,
        explainer=explainer,
        X=X,
        selected_actions=selected_actions,
    )

    row_values_df = add_shap_columns(
        df=sampled_df,
        shap_values=shap_values,
        feature_columns=feature_columns,
    )

    shap_columns = [f"shap_{feature}" for feature in feature_columns]

    importance_records = []

    for regime_name, regime_df in row_values_df.groupby("regime_name"):
        for feature_name, shap_column in zip(feature_columns, shap_columns):
            importance_records.append(
                {
                    "regime_name": regime_name,
                    "feature": feature_name,
                    "mean_abs_shap": float(regime_df[shap_column].abs().mean()),
                    "n_rows": len(regime_df),
                }
            )

    importance_df = pd.DataFrame(importance_records)

    return row_values_df, importance_df


def compute_local_shap_outputs(
    model,
    explainer,
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    Compute local SHAP values on the fixed local evaluation bank.

    The same context_id appears under all regimes.
    """

    sampled_df = sample_local_eval_rows(df)

    X = sampled_df[feature_columns].to_numpy(dtype=np.float32)
    sampled_df["surrogate_prediction"] = model.predict(X).astype(int)

    selected_actions = sampled_df["surrogate_prediction"].to_numpy(dtype=np.int64)

    shap_values = compute_selected_class_shap_values(
        model=model,
        explainer=explainer,
        X=X,
        selected_actions=selected_actions,
    )

    local_values_df = add_shap_columns(
        df=sampled_df,
        shap_values=shap_values,
        feature_columns=feature_columns,
    )

    return local_values_df


def run_shap_generation() -> None:
    """Generate global and local SHAP outputs."""

    model, metadata, feature_columns = load_surrogate_assets()

    if not SURROGATE_DATASET_WITH_SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {SURROGATE_DATASET_WITH_SPLIT_PATH}. "
            "Run src/train_surrogate.py first."
        )

    if not FIXED_LOCAL_EVAL_BANK_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {FIXED_LOCAL_EVAL_BANK_PATH}. "
            "Run src/collect_policy_data.py first."
        )

    surrogate_df = pd.read_csv(SURROGATE_DATASET_WITH_SPLIT_PATH)
    local_eval_df = pd.read_csv(FIXED_LOCAL_EVAL_BANK_PATH)

    validate_feature_columns(surrogate_df, feature_columns)
    validate_feature_columns(local_eval_df, feature_columns)

    explainer = shap.TreeExplainer(model)

    print("Computing global SHAP explanations...")
    global_row_values_df, global_importance_df = compute_global_shap_outputs(
        model=model,
        explainer=explainer,
        df=surrogate_df,
        feature_columns=feature_columns,
    )

    GLOBAL_SHAP_ROW_VALUES_PATH.parent.mkdir(parents=True, exist_ok=True)

    global_row_values_df.to_csv(GLOBAL_SHAP_ROW_VALUES_PATH, index=False)
    global_importance_df.to_csv(GLOBAL_SHAP_IMPORTANCE_PATH, index=False)

    print(f"Saved row-level global SHAP values to: {GLOBAL_SHAP_ROW_VALUES_PATH}")
    print(f"Saved global SHAP importance to: {GLOBAL_SHAP_IMPORTANCE_PATH}")

    print()
    print("Global SHAP importance preview:")
    print(global_importance_df.head(20))

    print()
    print("Computing local SHAP explanations...")
    local_values_df = compute_local_shap_outputs(
        model=model,
        explainer=explainer,
        df=local_eval_df,
        feature_columns=feature_columns,
    )

    local_values_df.to_csv(LOCAL_SHAP_VALUES_PATH, index=False)

    print(f"Saved local SHAP values to: {LOCAL_SHAP_VALUES_PATH}")
    print(f"Local SHAP rows: {len(local_values_df)}")

    print()
    print("Block 7 complete.")


if __name__ == "__main__":
    run_shap_generation()