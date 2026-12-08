import numpy as np

from environment import EPISODE_LENGTH, MealPlanningEnv


def main() -> None:
    env = MealPlanningEnv()

    state = env.reset("balanced")

    print("Initial state:")
    print(state)
    print()

    print("State feature names:")
    print(env.get_state_feature_names())
    print()

    print(f"State dimension: {env.get_state_dim()}")
    print(f"Action count: {env.get_action_count()}")
    print()

    done = False
    infos = []

    while not done:
        valid_actions = env.get_valid_action_indices()

        # For testing only: choose a random valid action.
        action = int(np.random.choice(valid_actions))

        next_state, reward, done, info = env.step(action)

        infos.append(info)

        print(
            f"step={info['step']:02d} "
            f"slot={info['meal_slot']:<9} "
            f"action={info['action']:02d} "
            f"type={info['tradeoff_type']:<25} "
            f"reward={reward:.3f} "
            f"budget={info['remaining_budget']:.2f} "
            f"expiry={info['expiry_urgency']:.3f}"
        )

    print()
    print(f"Episode complete: {len(infos)} steps")
    assert len(infos) == EPISODE_LENGTH


if __name__ == "__main__":
    main()