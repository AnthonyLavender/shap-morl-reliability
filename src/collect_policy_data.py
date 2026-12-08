from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from environment import (
    EPISODE_LENGTH,
    MEAL_SLOTS,
    WEIGHT_REGIMES,
    MealPlanningEnv,
)
from dqn_agent import DQNAgent


RANDOM_SEED = 42

MODEL_INPUT_PATH = Path("models/dqn_policy.pt")

POLICY_TRAJECTORY_PATH = Path("results/policy_greedy_trajectories.csv")
POLICY_BEHAVIOR_SUMMARY_PATH = Path("results/policy_behavior_summary.csv")
POLICY_TRADEOFF_DISTRIBUTION_PATH = Path("results/policy_tradeoff_distribution.csv")

POLICY_QUERY_DATASET_PATH = Path("results/policy_query_dataset.csv")
FIXED_LOCAL_EVAL_BANK_PATH = Path("results/fixed_local_evaluation_bank.csv")

# Used later for surrogate training/testing.
SURROGATE_BANK_EPISODES = 500

# Used later for local SHAP stability.
LOCAL_EVAL_BANK_EPISODES = 100


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_trained_agent(env: MealPlanningEnv) -> DQNAgent:
    """Load the trained DQN policy."""

    if not MODEL_INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Could not find trained model at {MODEL_INPUT_PATH}. "
            "Run src/train_dqn.py first."
        )

    agent = DQNAgent(
        state_dim=env.get_state_dim(),
        n_actions=env.get_action_count(),
    )

    agent.load(str(MODEL_INPUT_PATH))
    agent.policy_net.eval()
    agent.target_net.eval()

    return agent


def add_state_features_to_record(
    record: dict,
    state: np.ndarray,
    feature_names: list[str],
) -> dict:
    """Add state vector values to a result dictionary using named columns."""

    for feature_name, value in zip(feature_names, state):
        record[f"state_{feature_name}"] = float(value)

    return record


def run_greedy_policy_episode(
    env: MealPlanningEnv,
    agent: DQNAgent,
    regime_name: str,
) -> list[dict]:
    """
    Run one greedy policy episode for a given regime.

    This evaluates actual policy behaviour under one fixed weight vector.
    """

    state = env.reset(regime_name)
    feature_names = env.get_state_feature_names()

    done = False
    records = []

    while not done:
        state_before_action = state.copy()

        valid_actions = env.get_valid_action_indices()

        action = agent.select_action(
            state=state,
            valid_action_indices=valid_actions,
            epsilon=0.0,
        )

        next_state, scalarised_reward, done, info = env.step(action)

        record = {
            "regime_name": regime_name,
            "step": info["step"],
            "day_index": info["day_index"],
            "meal_slot": info["meal_slot"],
            "action": info["action"],
            "meal_id": info["meal_id"],
            "meal_name": info["meal_name"],
            "tradeoff_type": info["tradeoff_type"],
            "cost": info["cost"],
            "nutrition_score": info["nutrition_score"],
            "waste_score": info["waste_score"],
            "pantry_demand": info["pantry_demand"],
            "reward_cost": info["reward_cost"],
            "reward_nutrition": info["reward_nutrition"],
            "reward_waste": info["reward_waste"],
            "scalarised_reward": scalarised_reward,
            "remaining_budget": info["remaining_budget"],
            "nutrition_total": info["nutrition_total"],
            "pantry_pressure": info["pantry_pressure"],
            "expiry_urgency": info["expiry_urgency"],
            "w_cost": float(info["weights"][0]),
            "w_nutrition": float(info["weights"][1]),
            "w_waste": float(info["weights"][2]),
        }

        record = add_state_features_to_record(
            record=record,
            state=state_before_action,
            feature_names=feature_names,
        )

        records.append(record)

        state = next_state

    return records


def collect_greedy_policy_trajectories(
    env: MealPlanningEnv,
    agent: DQNAgent,
) -> pd.DataFrame:
    """Collect one greedy policy trajectory for each regime."""

    all_records = []

    for regime_name in WEIGHT_REGIMES.keys():
        regime_records = run_greedy_policy_episode(
            env=env,
            agent=agent,
            regime_name=regime_name,
        )

        all_records.extend(regime_records)

    trajectory_df = pd.DataFrame(all_records)

    return trajectory_df


def create_policy_behavior_summary(trajectory_df: pd.DataFrame) -> pd.DataFrame:
    """Create a per-regime behaviour summary from greedy policy trajectories."""

    summary_df = (
        trajectory_df
        .groupby("regime_name")
        .agg(
            total_scalarised_return=("scalarised_reward", "sum"),
            reward_cost_total=("reward_cost", "sum"),
            reward_nutrition_total=("reward_nutrition", "sum"),
            reward_waste_total=("reward_waste", "sum"),
            mean_meal_cost=("cost", "mean"),
            mean_nutrition_score=("nutrition_score", "mean"),
            mean_waste_score=("waste_score", "mean"),
            final_remaining_budget=("remaining_budget", "last"),
            final_nutrition_total=("nutrition_total", "last"),
            final_expiry_urgency=("expiry_urgency", "last"),
            unique_actions=("action", "nunique"),
            total_steps=("step", "count"),
        )
        .reset_index()
    )

    return summary_df


def create_tradeoff_distribution(trajectory_df: pd.DataFrame) -> pd.DataFrame:
    """Create per-regime counts and proportions of selected meal trade-off types."""

    counts = pd.crosstab(
        trajectory_df["regime_name"],
        trajectory_df["tradeoff_type"],
    )

    proportions = pd.crosstab(
        trajectory_df["regime_name"],
        trajectory_df["tradeoff_type"],
        normalize="index",
    )

    counts = counts.add_prefix("count_")
    proportions = proportions.add_prefix("prop_")

    distribution_df = pd.concat([counts, proportions], axis=1).reset_index()

    return distribution_df


def get_valid_actions_for_slot(
    env: MealPlanningEnv,
    meal_slot_index: int,
) -> np.ndarray:
    """Return valid action IDs for a given meal slot index."""

    meal_slot = MEAL_SLOTS[int(meal_slot_index)]

    valid_actions = env.meals.loc[
        env.meals["meal_slot"] == meal_slot,
        "meal_id",
    ].to_numpy(dtype=np.int64)

    return valid_actions


def generate_base_context_bank(
    env: MealPlanningEnv,
    bank_episodes: int,
    random_seed: int,
) -> pd.DataFrame:
    """
    Generate a bank of base environment contexts using random valid actions.

    These contexts exclude the objective weights conceptually.
    They are later expanded across all regimes.
    """

    rng = np.random.default_rng(random_seed)

    feature_names = env.get_state_feature_names()

    # Base context excludes only the final three objective weights.
    # This automatically supports both old and new state encodings.
    base_feature_names = feature_names[:-3]
    
    records = []
    context_id = 0

    for bank_episode in tqdm(
        range(bank_episodes),
        desc="Generating base contexts",
    ):
        state = env.reset("balanced")
        done = False

        while not done:
            day_index = env._get_day_index()
            meal_slot_index = env._get_meal_slot_index()
            meal_slot = env._get_current_meal_slot()

            record = {
                "context_id": context_id,
                "bank_episode": bank_episode,
                "step": env.current_step,
                "day_index": day_index,
                "meal_slot_index": meal_slot_index,
                "meal_slot": meal_slot,
            }

            base_state_values = state[: len(base_feature_names)]

            for feature_name, value in zip(base_feature_names, base_state_values):
                record[f"state_{feature_name}"] = float(value)

            records.append(record)
            context_id += 1

            valid_actions = env.get_valid_action_indices()
            random_action = int(rng.choice(valid_actions))

            state, _, done, _ = env.step(random_action)

    context_df = pd.DataFrame(records)

    return context_df


def expand_context_bank_with_policy_actions(
    env: MealPlanningEnv,
    agent: DQNAgent,
    base_context_df: pd.DataFrame,
    bank_name: str,
) -> pd.DataFrame:
    """
    Expand fixed base contexts across all regimes and query the DQN policy.

    This creates rows of:
    same base context + different weight vector + DQN-selected action.
    """

    feature_names = env.get_state_feature_names()

    # Base context excludes only the final three objective weights.
    base_feature_names = feature_names[:-3]

    records = []

    for _, row in tqdm(
        base_context_df.iterrows(),
        total=len(base_context_df),
        desc=f"Querying policy for {bank_name}",
    ):
        base_features = np.array(
            [row[f"state_{name}"] for name in base_feature_names],
            dtype=np.float32,
        )

        meal_slot_index = int(row["meal_slot_index"])
        valid_actions = get_valid_actions_for_slot(
            env=env,
            meal_slot_index=meal_slot_index,
        )

        for regime_name, weights in WEIGHT_REGIMES.items():
            state = np.concatenate(
                [base_features, weights.astype(np.float32)],
                dtype=np.float32,
            )

            policy_action = agent.select_action(
                state=state,
                valid_action_indices=valid_actions,
                epsilon=0.0,
            )

            selected_meal = env.meals.iloc[policy_action]

            record = {
                "bank_name": bank_name,
                "context_id": int(row["context_id"]),
                "bank_episode": int(row["bank_episode"]),
                "step": int(row["step"]),
                "day_index": int(row["day_index"]),
                "meal_slot_index": meal_slot_index,
                "meal_slot": row["meal_slot"],
                "regime_name": regime_name,
                "w_cost": float(weights[0]),
                "w_nutrition": float(weights[1]),
                "w_waste": float(weights[2]),
                "policy_action": int(policy_action),
                "meal_id": int(selected_meal["meal_id"]),
                "meal_name": str(selected_meal["meal_name"]),
                "tradeoff_type": str(selected_meal["tradeoff_type"]),
                "cost": float(selected_meal["cost"]),
                "nutrition_score": float(selected_meal["nutrition_score"]),
                "waste_score": float(selected_meal["waste_score"]),
                "pantry_demand": float(selected_meal["pantry_demand"]),
            }

            record = add_state_features_to_record(
                record=record,
                state=state,
                feature_names=feature_names,
            )

            records.append(record)

    expanded_df = pd.DataFrame(records)

    return expanded_df


def collect_policy_query_dataset(
    env: MealPlanningEnv,
    agent: DQNAgent,
) -> pd.DataFrame:
    """
    Collect policy-query data for later surrogate training and fidelity testing.

    This is not an arbitrary trajectory comparison.
    It queries the trained policy over a controlled bank of diverse states.
    """

    base_context_df = generate_base_context_bank(
        env=env,
        bank_episodes=SURROGATE_BANK_EPISODES,
        random_seed=RANDOM_SEED + 100,
    )

    query_df = expand_context_bank_with_policy_actions(
        env=env,
        agent=agent,
        base_context_df=base_context_df,
        bank_name="surrogate_query_bank",
    )

    return query_df


def collect_fixed_local_evaluation_bank(
    env: MealPlanningEnv,
    agent: DQNAgent,
) -> pd.DataFrame:
    """
    Collect the fixed evaluation bank for local SHAP stability.

    Rows with the same context_id represent the same base decision context
    evaluated under different objective weight regimes.
    """

    base_context_df = generate_base_context_bank(
        env=env,
        bank_episodes=LOCAL_EVAL_BANK_EPISODES,
        random_seed=RANDOM_SEED + 200,
    )

    local_eval_df = expand_context_bank_with_policy_actions(
        env=env,
        agent=agent,
        base_context_df=base_context_df,
        bank_name="fixed_local_eval_bank",
    )

    return local_eval_df


def run_policy_data_collection() -> None:
    """Run policy behaviour evaluation and policy-query data collection."""

    set_seed(RANDOM_SEED)

    POLICY_TRAJECTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    env = MealPlanningEnv()
    agent = load_trained_agent(env)

    print("Collecting greedy policy trajectories...")
    trajectory_df = collect_greedy_policy_trajectories(
        env=env,
        agent=agent,
    )

    behavior_summary_df = create_policy_behavior_summary(trajectory_df)
    tradeoff_distribution_df = create_tradeoff_distribution(trajectory_df)

    trajectory_df.to_csv(POLICY_TRAJECTORY_PATH, index=False)
    behavior_summary_df.to_csv(POLICY_BEHAVIOR_SUMMARY_PATH, index=False)
    tradeoff_distribution_df.to_csv(POLICY_TRADEOFF_DISTRIBUTION_PATH, index=False)

    print(f"Saved greedy trajectories to: {POLICY_TRAJECTORY_PATH}")
    print(f"Saved behaviour summary to: {POLICY_BEHAVIOR_SUMMARY_PATH}")
    print(f"Saved trade-off distribution to: {POLICY_TRADEOFF_DISTRIBUTION_PATH}")

    print()
    print("Policy behaviour summary:")
    print(behavior_summary_df)

    print()
    print("Policy trade-off distribution:")
    print(tradeoff_distribution_df)

    print()
    print("Collecting policy query dataset for surrogate stage...")
    query_df = collect_policy_query_dataset(
        env=env,
        agent=agent,
    )

    query_df.to_csv(POLICY_QUERY_DATASET_PATH, index=False)

    print(f"Saved policy query dataset to: {POLICY_QUERY_DATASET_PATH}")
    print(f"Policy query dataset rows: {len(query_df)}")

    print()
    print("Collecting fixed local evaluation bank...")
    local_eval_df = collect_fixed_local_evaluation_bank(
        env=env,
        agent=agent,
    )

    local_eval_df.to_csv(FIXED_LOCAL_EVAL_BANK_PATH, index=False)

    print(f"Saved fixed local evaluation bank to: {FIXED_LOCAL_EVAL_BANK_PATH}")
    print(f"Fixed local evaluation bank rows: {len(local_eval_df)}")

    print()
    print("Block 5 complete.")


if __name__ == "__main__":
    run_policy_data_collection()