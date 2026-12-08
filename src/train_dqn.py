from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from environment import EPISODE_LENGTH, WEIGHT_REGIMES, MealPlanningEnv
from dqn_agent import DQNAgent


RANDOM_SEED = 42

NUM_EPISODES = 5000

EPSILON_START = 1.00
EPSILON_END = 0.05
EPSILON_DECAY_EPISODES = 2000

MODEL_OUTPUT_PATH = Path("models/dqn_policy.pt")
TRAINING_LOG_PATH = Path("results/dqn_training_log.csv")


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_epsilon(episode_index: int) -> float:
    """Linearly decay epsilon over training episodes."""

    decay_progress = min(1.0, episode_index / EPSILON_DECAY_EPISODES)

    epsilon = EPSILON_START + decay_progress * (EPSILON_END - EPSILON_START)

    return float(epsilon)


def train_one_episode(
    env: MealPlanningEnv,
    agent: DQNAgent,
    regime_name: str,
    epsilon: float,
) -> dict:
    """Run one training episode for a specific weight regime."""

    state = env.reset(regime_name)

    done = False

    episode_return = 0.0
    reward_cost_total = 0.0
    reward_nutrition_total = 0.0
    reward_waste_total = 0.0

    losses = []
    step_count = 0

    while not done:
        valid_actions = env.get_valid_action_indices()

        action = agent.select_action(
            state=state,
            valid_action_indices=valid_actions,
            epsilon=epsilon,
        )

        next_state, reward, done, info = env.step(action)

        if done:
            next_valid_action_mask = np.zeros(
                env.get_action_count(),
                dtype=bool,
            )
        else:
            next_valid_actions = env.get_valid_action_indices()
            next_valid_action_mask = agent.make_action_mask(next_valid_actions)

        agent.store_transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            next_valid_action_mask=next_valid_action_mask,
        )

        loss = agent.optimise_model()

        if loss is not None:
            losses.append(loss)

        episode_return += reward
        reward_cost_total += info["reward_cost"]
        reward_nutrition_total += info["reward_nutrition"]
        reward_waste_total += info["reward_waste"]

        state = next_state
        step_count += 1

    mean_loss = float(np.mean(losses)) if losses else np.nan

    return {
        "regime_name": regime_name,
        "episode_return": episode_return,
        "reward_cost_total": reward_cost_total,
        "reward_nutrition_total": reward_nutrition_total,
        "reward_waste_total": reward_waste_total,
        "mean_loss": mean_loss,
        "steps": step_count,
    }


def train_dqn() -> None:
    """Train one weighted-sum DQN policy across all fixed weight regimes."""

    set_seed(RANDOM_SEED)

    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRAINING_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    env = MealPlanningEnv()

    agent = DQNAgent(
        state_dim=env.get_state_dim(),
        n_actions=env.get_action_count(),
    )

    regime_names = list(WEIGHT_REGIMES.keys())

    training_logs = []

    progress_bar = tqdm(range(NUM_EPISODES), desc="Training DQN")

    for episode_index in progress_bar:
        regime_name = regime_names[episode_index % len(regime_names)]
        epsilon = get_epsilon(episode_index)

        episode_result = train_one_episode(
            env=env,
            agent=agent,
            regime_name=regime_name,
            epsilon=epsilon,
        )

        episode_result["episode"] = episode_index
        episode_result["epsilon"] = epsilon

        training_logs.append(episode_result)

        if (episode_index + 1) % 100 == 0:
            recent_logs = training_logs[-100:]

            mean_return = float(
                np.mean([log["episode_return"] for log in recent_logs])
            )

            mean_loss = float(
                np.nanmean([log["mean_loss"] for log in recent_logs])
            )

            progress_bar.set_postfix(
                {
                    "mean_return_100": round(mean_return, 3),
                    "mean_loss_100": round(mean_loss, 4),
                    "epsilon": round(epsilon, 3),
                }
            )

    agent.save(str(MODEL_OUTPUT_PATH))

    training_log_df = pd.DataFrame(training_logs)
    training_log_df.to_csv(TRAINING_LOG_PATH, index=False)

    print()
    print(f"Saved trained DQN policy to: {MODEL_OUTPUT_PATH}")
    print(f"Saved training log to: {TRAINING_LOG_PATH}")

    print()
    print("Final 10 training episodes:")
    print(training_log_df.tail(10))


if __name__ == "__main__":
    train_dqn()