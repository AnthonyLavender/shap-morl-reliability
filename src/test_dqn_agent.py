import numpy as np

from environment import MealPlanningEnv
from dqn_agent import DQNAgent


def main() -> None:
    env = MealPlanningEnv()

    agent = DQNAgent(
        state_dim=env.get_state_dim(),
        n_actions=env.get_action_count(),
    )

    state = env.reset("balanced")
    valid_actions = env.get_valid_action_indices()

    print("State dimension:", env.get_state_dim())
    print("Action count:", env.get_action_count())
    print("Valid actions at first step:", valid_actions)
    print()

    action = agent.select_action(
        state=state,
        valid_action_indices=valid_actions,
        epsilon=0.0,
    )

    print("Selected greedy action:", action)
    print("Is action valid?", action in valid_actions)

    next_state, reward, done, info = env.step(action)

    if done:
        next_valid_mask = np.zeros(env.get_action_count(), dtype=bool)
    else:
        next_valid_actions = env.get_valid_action_indices()
        next_valid_mask = agent.make_action_mask(next_valid_actions)

    agent.store_transition(
        state=state,
        action=action,
        reward=reward,
        next_state=next_state,
        done=done,
        next_valid_action_mask=next_valid_mask,
    )

    print("Replay buffer size:", len(agent.replay_buffer))

    loss = agent.optimise_model()

    print("Optimisation loss:", loss)
    print()
    print("Block 3 test complete.")


if __name__ == "__main__":
    main()