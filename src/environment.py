from pathlib import Path

import numpy as np
import pandas as pd


MEAL_DATA_PATH = Path("data/meals.csv")

MEAL_SLOTS = ["breakfast", "lunch", "dinner"]

EPISODE_LENGTH = 21
MEALS_PER_DAY = 3
DAYS_PER_WEEK = 7

DEFAULT_WEEKLY_BUDGET = 75.0
WEEKLY_NUTRITION_TARGET = 14.0


WEIGHT_REGIMES = {
    "balanced": np.array([0.34, 0.33, 0.33], dtype=np.float32),
    "mild_cost": np.array([0.50, 0.25, 0.25], dtype=np.float32),
    "mild_nutrition": np.array([0.25, 0.50, 0.25], dtype=np.float32),
    "mild_waste": np.array([0.25, 0.25, 0.50], dtype=np.float32),
    "strong_cost": np.array([0.80, 0.10, 0.10], dtype=np.float32),
    "strong_nutrition": np.array([0.10, 0.80, 0.10], dtype=np.float32),
    "strong_waste": np.array([0.10, 0.10, 0.80], dtype=np.float32),
}


class MealPlanningEnv:
    """
    Controlled weekly meal-planning environment for weighted-sum MORL.

    The environment exposes a fixed 21-step episode and returns:
    - state vector
    - scalarised reward
    - done flag
    - diagnostic info containing the original reward vector
    """

    def __init__(
        self,
        meal_data_path: Path = MEAL_DATA_PATH,
        weekly_budget: float = DEFAULT_WEEKLY_BUDGET,
        nutrition_target: float = WEEKLY_NUTRITION_TARGET,
    ) -> None:
        self.meal_data_path = meal_data_path
        self.weekly_budget = float(weekly_budget)
        self.nutrition_target = float(nutrition_target)

        self.meals = self._load_meals()
        self.n_actions = len(self.meals)
        self.state_dim = 12

        self.current_regime_name: str | None = None
        self.current_weights: np.ndarray | None = None

        self.current_step = 0
        self.remaining_budget = self.weekly_budget
        self.nutrition_total = 0.0
        self.pantry_pressure = 0.0
        self.expiry_urgency = 0.0

        self.selected_meal_ids: list[int] = []
        self.selected_tradeoff_types: list[str] = []

    def _load_meals(self) -> pd.DataFrame:
        """Load the fixed meal CSV and perform basic validation."""

        if not self.meal_data_path.exists():
            raise FileNotFoundError(
                f"Could not find meal dataset at {self.meal_data_path}. "
                "Run src/generate_meals.py first."
            )

        meals = pd.read_csv(self.meal_data_path)

        required_columns = {
            "meal_id",
            "meal_name",
            "meal_slot",
            "tradeoff_type",
            "cost",
            "nutrition_score",
            "waste_score",
            "pantry_demand",
        }

        missing_columns = required_columns - set(meals.columns)

        if missing_columns:
            raise ValueError(f"Meal dataset missing columns: {missing_columns}")

        meals = meals.sort_values("meal_id").reset_index(drop=True)

        expected_ids = list(range(len(meals)))
        actual_ids = meals["meal_id"].astype(int).tolist()

        if actual_ids != expected_ids:
            raise ValueError("meal_id values must be consecutive integers starting at 0.")

        invalid_slots = set(meals["meal_slot"]) - set(MEAL_SLOTS)

        if invalid_slots:
            raise ValueError(f"Invalid meal slots found: {invalid_slots}")

        return meals

    def reset(self, regime_name: str) -> np.ndarray:
        """
        Reset the environment for one weekly episode under a given weight regime.

        Returns the initial state vector.
        """

        if regime_name not in WEIGHT_REGIMES:
            raise ValueError(f"Unknown regime: {regime_name}")

        self.current_regime_name = regime_name
        self.current_weights = WEIGHT_REGIMES[regime_name]

        self.current_step = 0
        self.remaining_budget = self.weekly_budget
        self.nutrition_total = 0.0
        self.pantry_pressure = 0.0
        self.expiry_urgency = 0.0

        self.selected_meal_ids = []
        self.selected_tradeoff_types = []

        return self._get_state()

    def _get_day_index(self) -> int:
        """Return current day index in the range 0-6."""
        return self.current_step // MEALS_PER_DAY

    def _get_meal_slot_index(self) -> int:
        """Return current meal slot index: 0=breakfast, 1=lunch, 2=dinner."""
        return self.current_step % MEALS_PER_DAY

    def _get_current_meal_slot(self) -> str:
        """Return current meal slot name."""
        return MEAL_SLOTS[self._get_meal_slot_index()]

    def get_valid_action_indices(self) -> np.ndarray:
        """
        Return meal IDs valid for the current meal slot.

        The DQN will later use this to mask invalid actions.
        """

        current_slot = self._get_current_meal_slot()

        valid_ids = self.meals.loc[
            self.meals["meal_slot"] == current_slot,
            "meal_id",
        ].to_numpy(dtype=np.int64)

        return valid_ids

    def _get_repetition_pressure(self) -> float:
        """
        Compute a simple repetition indicator from previous selected meals.

        This is a scalar summary, not an additional objective.
        """

        if len(self.selected_meal_ids) == 0:
            return 0.0

        meal_counts = pd.Series(self.selected_meal_ids).value_counts()
        max_count = int(meal_counts.max())

        repetition_pressure = (max_count - 1) / max(1, EPISODE_LENGTH - 1)

        return float(np.clip(repetition_pressure, 0.0, 1.0))

    def _get_state(self) -> np.ndarray:
        """Return the current numeric state vector."""

        if self.current_weights is None:
            raise RuntimeError("Environment must be reset before calling _get_state().")

        day_index = self._get_day_index()
        meal_slot_index = self._get_meal_slot_index()

        day_norm = day_index / (DAYS_PER_WEEK - 1)

        is_breakfast = 1.0 if meal_slot_index == 0 else 0.0
        is_lunch = 1.0 if meal_slot_index == 1 else 0.0
        is_dinner = 1.0 if meal_slot_index == 2 else 0.0

        remaining_budget_norm = self.remaining_budget / self.weekly_budget
        remaining_budget_norm = float(np.clip(remaining_budget_norm, 0.0, 1.0))

        nutrition_gap = max(0.0, self.nutrition_target - self.nutrition_total)
        nutrition_gap_norm = nutrition_gap / self.nutrition_target
        nutrition_gap_norm = float(np.clip(nutrition_gap_norm, 0.0, 1.0))

        repetition_pressure = self._get_repetition_pressure()

        state = np.array(
            [
                day_norm,
                is_breakfast,
                is_lunch,
                is_dinner,
                remaining_budget_norm,
                nutrition_gap_norm,
                self.pantry_pressure,
                self.expiry_urgency,
                repetition_pressure,
                self.current_weights[0],
                self.current_weights[1],
                self.current_weights[2],
            ],
            dtype=np.float32,
        )

        return state
    
    def _compute_reward_vector(self, meal: pd.Series) -> np.ndarray:
        """
        Compute the three-objective reward vector.

        Reward order:
        [cost reward, nutrition reward, waste reward]
        """

        cost = float(meal["cost"])
        nutrition_score = float(meal["nutrition_score"])
        waste_score = float(meal["waste_score"])

        max_meal_cost = float(self.meals["cost"].max())

        overspend = max(0.0, cost - self.remaining_budget)
        overspend_ratio = overspend / self.weekly_budget

        reward_cost = -((cost / max_meal_cost) + 4.0 * overspend_ratio)

        nutrition_gap_before = max(0.0, self.nutrition_target - self.nutrition_total)
        reward_nutrition = min(nutrition_score, nutrition_gap_before)

        reward_waste = -(
            3.0 * waste_score
            + 2.0 * self.expiry_urgency
        )

        reward_vector = np.array(
            [reward_cost, reward_nutrition, reward_waste],
            dtype=np.float32,
        )

        return reward_vector

    def _update_pantry_and_expiry(self, meal: pd.Series) -> None:
        """
        Update numeric pantry pressure and expiry urgency.

        This is intentionally simple.
        It is not ingredient-level pantry tracking.
        """

        pantry_demand = float(meal["pantry_demand"])
        waste_score = float(meal["waste_score"])

        self.pantry_pressure = min(
            1.0,
            0.90 * self.pantry_pressure + 0.15 * pantry_demand,
        )

        self.expiry_urgency = min(
            1.0,
            self.expiry_urgency
            + 0.05 * self.pantry_pressure
            + 0.03 * waste_score,
        )

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """
        Apply one meal-selection action.

        Returns:
        - next_state
        - scalarised_reward
        - done
        - info dictionary
        """

        if self.current_weights is None:
            raise RuntimeError("Environment must be reset before calling step().")

        if self.current_step >= EPISODE_LENGTH:
            raise RuntimeError("Episode is already done. Call reset().")

        action = int(action)

        if action < 0 or action >= self.n_actions:
            raise ValueError(f"Invalid action index: {action}")

        valid_actions = self.get_valid_action_indices()

        if action not in valid_actions:
            current_slot = self._get_current_meal_slot()
            raise ValueError(
                f"Action {action} is not valid for meal slot '{current_slot}'. "
                "Use get_valid_action_indices() to select a valid action."
            )

        meal = self.meals.iloc[action]

        self._update_pantry_and_expiry(meal)

        reward_vector = self._compute_reward_vector(meal)
        scalarised_reward = float(np.dot(self.current_weights, reward_vector))

        self.remaining_budget -= float(meal["cost"])
        self.nutrition_total += float(meal["nutrition_score"])

        self.selected_meal_ids.append(int(meal["meal_id"]))
        self.selected_tradeoff_types.append(str(meal["tradeoff_type"]))

        info = {
            "regime_name": self.current_regime_name,
            "weights": self.current_weights.copy(),
            "step": self.current_step,
            "day_index": self._get_day_index(),
            "meal_slot": self._get_current_meal_slot(),
            "action": action,
            "meal_id": int(meal["meal_id"]),
            "meal_name": str(meal["meal_name"]),
            "tradeoff_type": str(meal["tradeoff_type"]),
            "cost": float(meal["cost"]),
            "nutrition_score": float(meal["nutrition_score"]),
            "waste_score": float(meal["waste_score"]),
            "pantry_demand": float(meal["pantry_demand"]),
            "reward_cost": float(reward_vector[0]),
            "reward_nutrition": float(reward_vector[1]),
            "reward_waste": float(reward_vector[2]),
            "scalarised_reward": scalarised_reward,
            "remaining_budget": float(self.remaining_budget),
            "nutrition_total": float(self.nutrition_total),
            "pantry_pressure": float(self.pantry_pressure),
            "expiry_urgency": float(self.expiry_urgency),
        }

        self.current_step += 1
        done = self.current_step >= EPISODE_LENGTH

        next_state = (
            self._get_state()
            if not done
            else np.zeros(self.state_dim, dtype=np.float32)
        )

        return next_state, scalarised_reward, done, info

    def get_state_feature_names(self) -> list[str]:
        """Return state feature names in the same order as the state vector."""

        return [
            "day_norm",
            "is_breakfast",
            "is_lunch",
            "is_dinner",
            "remaining_budget_norm",
            "nutrition_gap_norm",
            "pantry_pressure",
            "expiry_urgency",
            "repetition_pressure",
            "w_cost",
            "w_nutrition",
            "w_waste",
        ]

    def get_action_count(self) -> int:
        """Return the number of global meal actions."""
        return self.n_actions

    def get_state_dim(self) -> int:
        """Return the state vector dimension."""
        return self.state_dim