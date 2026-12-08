from collections import deque, namedtuple
import random

import numpy as np
import torch
from torch import nn
from torch import optim
import torch.nn.functional as F


Transition = namedtuple(
    "Transition",
    [
        "state",
        "action",
        "reward",
        "next_state",
        "done",
        "next_valid_action_mask",
    ],
)


class ReplayBuffer:
    """Simple replay buffer for DQN training."""

    def __init__(self, capacity: int) -> None:
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_valid_action_mask: np.ndarray,
    ) -> None:
        """Store one transition."""

        transition = Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            next_valid_action_mask=next_valid_action_mask,
        )

        self.buffer.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        """Sample a random batch of transitions."""

        return random.sample(self.buffer, batch_size)

    def __len__(self) -> int:
        """Return current number of stored transitions."""

        return len(self.buffer)


class DQN(nn.Module):
    """Feed-forward DQN mapping state vectors to action Q-values."""

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return Q-values for all actions."""

        return self.network(x)


class DQNAgent:
    """
    Weighted-sum DQN agent.

    The weight vector is already included in the state by the environment.
    """

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        learning_rate: float = 1e-3,
        gamma: float = 0.95,
        buffer_capacity: int = 50_000,
        batch_size: int = 64,
        target_update_frequency: int = 250,
        device: str | None = None,
    ) -> None:
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        self.policy_net = DQN(
            state_dim=state_dim,
            n_actions=n_actions,
        ).to(self.device)

        self.target_net = DQN(
            state_dim=state_dim,
            n_actions=n_actions,
        ).to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=learning_rate,
        )

        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        self.optimisation_steps = 0

    def make_action_mask(self, valid_action_indices: np.ndarray) -> np.ndarray:
        """
        Create a boolean mask over all actions.

        True means the action is valid.
        False means the action is invalid.
        """

        mask = np.zeros(self.n_actions, dtype=bool)
        mask[valid_action_indices] = True

        return mask

    def select_action(
        self,
        state: np.ndarray,
        valid_action_indices: np.ndarray,
        epsilon: float,
    ) -> int:
        """
        Select an action using epsilon-greedy exploration with invalid-action masking.
        """

        if random.random() < epsilon:
            return int(np.random.choice(valid_action_indices))

        state_tensor = torch.tensor(
            state,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_net(state_tensor).squeeze(0)

        valid_mask = torch.zeros(
            self.n_actions,
            dtype=torch.bool,
            device=self.device,
        )

        valid_mask[
            torch.tensor(
                valid_action_indices,
                dtype=torch.long,
                device=self.device,
            )
        ] = True

        masked_q_values = q_values.masked_fill(~valid_mask, -1e9)

        action = int(torch.argmax(masked_q_values).item())

        return action

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_valid_action_mask: np.ndarray,
    ) -> None:
        """Store one transition in the replay buffer."""

        self.replay_buffer.push(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            next_valid_action_mask=next_valid_action_mask,
        )

    def optimise_model(self) -> float | None:
        """
        Perform one DQN optimisation step.

        Returns the loss value, or None if there is not enough replay data yet.
        """

        if len(self.replay_buffer) < self.batch_size:
            return None

        transitions = self.replay_buffer.sample(self.batch_size)
        batch = Transition(*zip(*transitions))

        state_batch = torch.tensor(
            np.array(batch.state),
            dtype=torch.float32,
            device=self.device,
        )

        action_batch = torch.tensor(
            batch.action,
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(1)

        reward_batch = torch.tensor(
            batch.reward,
            dtype=torch.float32,
            device=self.device,
        )

        next_state_batch = torch.tensor(
            np.array(batch.next_state),
            dtype=torch.float32,
            device=self.device,
        )

        done_batch = torch.tensor(
            batch.done,
            dtype=torch.bool,
            device=self.device,
        )

        next_valid_action_mask_batch = torch.tensor(
            np.array(batch.next_valid_action_mask),
            dtype=torch.bool,
            device=self.device,
        )

        current_q_values = self.policy_net(state_batch).gather(
            1,
            action_batch,
        ).squeeze(1)

        with torch.no_grad():
            next_q_values_all = self.target_net(next_state_batch)

            masked_next_q_values = next_q_values_all.masked_fill(
                ~next_valid_action_mask_batch,
                -1e9,
            )

            max_next_q_values = masked_next_q_values.max(dim=1).values

            max_next_q_values = torch.where(
                done_batch,
                torch.zeros_like(max_next_q_values),
                max_next_q_values,
            )

            target_q_values = reward_batch + self.gamma * max_next_q_values

        loss = F.smooth_l1_loss(current_q_values, target_q_values)

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_net.parameters(),
            max_norm=10.0,
        )

        self.optimizer.step()

        self.optimisation_steps += 1

        if self.optimisation_steps % self.target_update_frequency == 0:
            self.update_target_network()

        return float(loss.item())

    def update_target_network(self) -> None:
        """Copy policy network weights into the target network."""

        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path: str) -> None:
        """Save the policy network."""

        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "state_dim": self.state_dim,
                "n_actions": self.n_actions,
            },
            path,
        )

    def load(self, path: str) -> None:
        """Load the policy network."""

        checkpoint = torch.load(
            path,
            map_location=self.device,
        )

        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])