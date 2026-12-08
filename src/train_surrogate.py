from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

from environment import MealPlanningEnv


RANDOM_SEED = 42

POLICY_QUERY_DATASET_PATH = Path("results/policy_query_dataset.csv")

SURROGATE_MODEL_PATH = Path("models/random_forest_surrogate.pkl")
SURROGATE_METADATA_PATH = Path("models/random_forest_surrogate_metadata.json")

SURROGATE_DATASET_WITH_SPLIT_PATH = Path("results/surrogate_dataset_with_split.csv")
SURROGATE_FIDELITY_METRICS_PATH = Path("results/surrogate_fidelity_metrics.csv")
SURROGATE_TEST_PREDICTIONS_PATH = Path("results/surrogate_test_predictions.csv")

TEST_SIZE = 0.25

# For a smoke test, you may temporarily set this to 7000.
# For the real run, keep it as None.
MAX_ROWS_FOR_SMOKE_TEST = None


def load_policy_query_dataset() -> pd.DataFrame:
    """Load the DQN policy-query dataset collected in Block 5."""

    if not POLICY_QUERY_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {POLICY_QUERY_DATASET_PATH}. "
            "Run src/collect_policy_data.py first."
        )

    df = pd.read_csv(POLICY_QUERY_DATASET_PATH)

    if MAX_ROWS_FOR_SMOKE_TEST is not None and len(df) > MAX_ROWS_FOR_SMOKE_TEST:
        df = (
            df.sample(
                n=MAX_ROWS_FOR_SMOKE_TEST,
                random_state=RANDOM_SEED,
            )
            .sort_values(["context_id", "regime_name"])
            .reset_index(drop=True)
        )

    return df


def get_feature_columns() -> list[str]:
    """
    Get surrogate input feature columns.

    These are exactly the environment state features:
    base state + objective weight vector.
    """

    env = MealPlanningEnv()

    feature_columns = [
        f"state_{feature_name}"
        for feature_name in env.get_state_feature_names()
    ]

    return feature_columns


def validate_surrogate_input(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    """Validate that the surrogate dataset has the required columns."""

    required_columns = set(feature_columns) | {
        "context_id",
        "regime_name",
        "policy_action",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Surrogate dataset is missing columns: {missing_columns}")


def create_group_train_test_split(df: pd.DataFrame) -> pd.DataFrame:
    """
    Split the surrogate dataset using context_id groups.

    This prevents the same base context appearing in both train and test.
    """

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
    )

    groups = df["context_id"].to_numpy()

    train_index, test_index = next(
        splitter.split(
            X=df,
            y=df["policy_action"],
            groups=groups,
        )
    )

    df = df.copy()
    df["split"] = "train"
    df.loc[test_index, "split"] = "test"

    return df


def train_random_forest_surrogate(
    train_df: pd.DataFrame,
    feature_columns: list[str],
) -> RandomForestClassifier:
    """
    Train the constrained RandomForest surrogate.

    This model is intentionally limited so that fidelity should not be perfect.
    """

    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=RANDOM_SEED,
    )

    X_train = train_df[feature_columns].to_numpy(dtype=np.float32)
    y_train = train_df["policy_action"].to_numpy(dtype=np.int64)

    model.fit(X_train, y_train)

    return model


def evaluate_predictions(
    df: pd.DataFrame,
    prediction_column: str,
    label: str,
) -> dict:
    """Compute top-1 accuracy and macro-F1."""

    y_true = df["policy_action"].to_numpy(dtype=np.int64)
    y_pred = df[prediction_column].to_numpy(dtype=np.int64)

    return {
        "scope": label,
        "n_rows": len(df),
        "top1_accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
    }


def evaluate_surrogate_fidelity(
    df: pd.DataFrame,
    model: RandomForestClassifier,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate surrogate fidelity overall and per regime."""

    df = df.copy()

    X = df[feature_columns].to_numpy(dtype=np.float32)
    df["surrogate_prediction"] = model.predict(X).astype(int)

    metric_records = []

    for split_name in ["train", "test"]:
        split_df = df[df["split"] == split_name]

        metric_records.append(
            evaluate_predictions(
                df=split_df,
                prediction_column="surrogate_prediction",
                label=f"{split_name}_overall",
            )
        )

        for regime_name, regime_df in split_df.groupby("regime_name"):
            metric_records.append(
                evaluate_predictions(
                    df=regime_df,
                    prediction_column="surrogate_prediction",
                    label=f"{split_name}_{regime_name}",
                )
            )

    metrics_df = pd.DataFrame(metric_records)

    test_predictions_df = df[df["split"] == "test"].copy()

    return metrics_df, test_predictions_df


def save_surrogate_model(
    model: RandomForestClassifier,
    feature_columns: list[str],
) -> None:
    """Save surrogate model and metadata."""

    SURROGATE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(SURROGATE_MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    metadata = {
        "model_type": "RandomForestClassifier",
        "feature_columns": feature_columns,
        "target_column": "policy_action",
        "random_seed": RANDOM_SEED,
        "hyperparameters": {
            "n_estimators": 50,
            "max_depth": 5,
            "min_samples_split": 10,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
        },
        "classes": [int(cls) for cls in model.classes_],
    }

    with open(SURROGATE_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)


def run_surrogate_training() -> None:
    """Run surrogate training and fidelity evaluation."""

    df = load_policy_query_dataset()
    feature_columns = get_feature_columns()

    validate_surrogate_input(
        df=df,
        feature_columns=feature_columns,
    )

    df = create_group_train_test_split(df)

    train_df = df[df["split"] == "train"].copy()

    print("Training constrained RandomForest surrogate...")
    print(f"Training rows: {len(train_df)}")
    print(f"Feature columns: {feature_columns}")

    model = train_random_forest_surrogate(
        train_df=train_df,
        feature_columns=feature_columns,
    )

    metrics_df, test_predictions_df = evaluate_surrogate_fidelity(
        df=df,
        model=model,
        feature_columns=feature_columns,
    )

    save_surrogate_model(
        model=model,
        feature_columns=feature_columns,
    )

    df.to_csv(SURROGATE_DATASET_WITH_SPLIT_PATH, index=False)
    metrics_df.to_csv(SURROGATE_FIDELITY_METRICS_PATH, index=False)
    test_predictions_df.to_csv(SURROGATE_TEST_PREDICTIONS_PATH, index=False)

    print()
    print(f"Saved surrogate model to: {SURROGATE_MODEL_PATH}")
    print(f"Saved surrogate metadata to: {SURROGATE_METADATA_PATH}")
    print(f"Saved surrogate dataset split to: {SURROGATE_DATASET_WITH_SPLIT_PATH}")
    print(f"Saved fidelity metrics to: {SURROGATE_FIDELITY_METRICS_PATH}")
    print(f"Saved test predictions to: {SURROGATE_TEST_PREDICTIONS_PATH}")

    print()
    print("Surrogate fidelity metrics:")
    print(metrics_df)

    test_overall = metrics_df[metrics_df["scope"] == "test_overall"].iloc[0]

    print()
    print("Critical fidelity check:")
    print(f"Test top-1 accuracy: {test_overall['top1_accuracy']:.4f}")
    print(f"Test macro-F1: {test_overall['macro_f1']:.4f}")

    if test_overall["top1_accuracy"] >= 0.999:
        print("WARNING: surrogate fidelity is almost perfect. This may weaken the study.")
    elif test_overall["top1_accuracy"] < 0.60:
        print("WARNING: surrogate fidelity may be too low for reliable SHAP analysis.")
    else:
        print("Surrogate fidelity is in a usable range.")


if __name__ == "__main__":
    run_surrogate_training()