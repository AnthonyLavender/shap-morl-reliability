from pathlib import Path

import numpy as np
import pandas as pd


# Fixed seed so the generated meal dataset is reproducible.
RANDOM_SEED = 42

# 33 meals per slot gives 99 total meals:
# 33 breakfast + 33 lunch + 33 dinner.
N_MEALS_PER_SLOT = 33

MEAL_SLOTS = ["breakfast", "lunch", "dinner"]

OUTPUT_PATH = Path("data/meals.csv")


# Each trade-off type deliberately makes one or more objectives worse.
# This prevents the dataset from containing "perfect" meals that are:
# cheap + nutritious + low waste.
#
# Each trade-off type contains internal variants to create richer action diversity
# without increasing the action space beyond 99 meals.
#
# pantry_demand is NOT an ingredient list.
# It is a numeric scalar used later by the environment to update
# pantry pressure and expiry urgency.
TRADEOFF_TYPES = {
    "cheap_low_nutrition": [
        {
            "variant_type": "very_cheap_very_low_nutrition",
            "cost": (1.20, 2.20),
            "nutrition_score": (0.20, 0.35),
            "waste_score": (0.45, 0.80),
            "pantry_demand": (0.35, 0.75),
        },
        {
            "variant_type": "cheap_low_nutrition_medium_waste",
            "cost": (2.00, 3.20),
            "nutrition_score": (0.30, 0.48),
            "waste_score": (0.30, 0.60),
            "pantry_demand": (0.25, 0.60),
        },
        {
            "variant_type": "cheap_low_nutrition_high_pantry",
            "cost": (1.50, 3.00),
            "nutrition_score": (0.25, 0.42),
            "waste_score": (0.50, 0.85),
            "pantry_demand": (0.65, 0.95),
        },
    ],

    "cheap_high_waste": [
        {
            "variant_type": "very_cheap_high_waste",
            "cost": (1.20, 2.40),
            "nutrition_score": (0.40, 0.58),
            "waste_score": (0.75, 1.00),
            "pantry_demand": (0.65, 0.95),
        },
        {
            "variant_type": "cheap_moderate_nutrition_high_waste",
            "cost": (2.00, 3.50),
            "nutrition_score": (0.50, 0.68),
            "waste_score": (0.70, 0.95),
            "pantry_demand": (0.55, 0.90),
        },
        {
            "variant_type": "cheap_high_waste_high_pantry",
            "cost": (1.50, 3.20),
            "nutrition_score": (0.45, 0.62),
            "waste_score": (0.80, 1.00),
            "pantry_demand": (0.80, 1.00),
        },
    ],

    "high_nutrition_high_cost": [
        {
            "variant_type": "very_high_nutrition_very_high_cost",
            "cost": (7.00, 9.50),
            "nutrition_score": (0.90, 1.00),
            "waste_score": (0.45, 0.75),
            "pantry_demand": (0.55, 0.90),
        },
        {
            "variant_type": "high_nutrition_high_cost_medium_waste",
            "cost": (5.50, 7.50),
            "nutrition_score": (0.78, 0.92),
            "waste_score": (0.35, 0.60),
            "pantry_demand": (0.45, 0.75),
        },
        {
            "variant_type": "high_nutrition_high_cost_high_pantry",
            "cost": (6.00, 8.80),
            "nutrition_score": (0.82, 1.00),
            "waste_score": (0.50, 0.80),
            "pantry_demand": (0.70, 1.00),
        },
    ],

    "low_waste_high_cost": [
        {
            "variant_type": "very_low_waste_very_high_cost",
            "cost": (6.50, 9.00),
            "nutrition_score": (0.45, 0.68),
            "waste_score": (0.03, 0.15),
            "pantry_demand": (0.15, 0.35),
        },
        {
            "variant_type": "low_waste_high_cost_medium_nutrition",
            "cost": (5.00, 7.50),
            "nutrition_score": (0.50, 0.75),
            "waste_score": (0.08, 0.25),
            "pantry_demand": (0.20, 0.45),
        },
        {
            "variant_type": "low_waste_high_cost_low_pantry",
            "cost": (5.50, 8.50),
            "nutrition_score": (0.40, 0.65),
            "waste_score": (0.05, 0.22),
            "pantry_demand": (0.10, 0.30),
        },
    ],

    "low_waste_low_nutrition": [
        {
            "variant_type": "low_waste_very_low_nutrition",
            "cost": (2.20, 4.00),
            "nutrition_score": (0.18, 0.35),
            "waste_score": (0.03, 0.18),
            "pantry_demand": (0.15, 0.40),
        },
        {
            "variant_type": "medium_cost_low_waste_low_nutrition",
            "cost": (3.00, 4.80),
            "nutrition_score": (0.30, 0.50),
            "waste_score": (0.05, 0.25),
            "pantry_demand": (0.20, 0.45),
        },
        {
            "variant_type": "simple_low_waste_low_nutrition",
            "cost": (2.50, 4.30),
            "nutrition_score": (0.25, 0.45),
            "waste_score": (0.08, 0.28),
            "pantry_demand": (0.10, 0.35),
        },
    ],
}


def sample_range(rng: np.random.Generator, value_range: tuple[float, float]) -> float:
    """Sample a rounded float from a controlled numeric range."""
    low, high = value_range
    return round(float(rng.uniform(low, high)), 3)


def generate_meal(
    rng: np.random.Generator,
    meal_id: int,
    meal_slot: str,
    tradeoff_type: str,
) -> dict:
    """
    Generate one meal template from a predefined trade-off category.

    Each generated row becomes one possible action for the DQN.
    Internal variants create richer diversity while preserving the main
    trade-off category.
    """

    variants = TRADEOFF_TYPES[tradeoff_type]
    variant_index = int(rng.integers(0, len(variants)))
    ranges = variants[variant_index]

    variant_type = ranges["variant_type"]

    return {
        "meal_id": meal_id,
        "meal_name": f"{meal_slot}_{tradeoff_type}_{variant_type}_{meal_id}",
        "meal_slot": meal_slot,
        "tradeoff_type": tradeoff_type,
        "variant_type": variant_type,
        "cost": sample_range(rng, ranges["cost"]),
        "nutrition_score": sample_range(rng, ranges["nutrition_score"]),
        "waste_score": sample_range(rng, ranges["waste_score"]),
        "pantry_demand": sample_range(rng, ranges["pantry_demand"]),
    }


def generate_meal_dataset() -> pd.DataFrame:
    """
    Generate a fixed meal dataset with enforced objective trade-offs.

    The output is deterministic because the random seed is fixed.
    """

    rng = np.random.default_rng(RANDOM_SEED)

    tradeoff_cycle = [
        "cheap_low_nutrition",
        "cheap_high_waste",
        "high_nutrition_high_cost",
        "low_waste_high_cost",
        "low_waste_low_nutrition",
    ]

    meals = []
    meal_id = 0

    for meal_slot in MEAL_SLOTS:
        for i in range(N_MEALS_PER_SLOT):
            tradeoff_type = tradeoff_cycle[i % len(tradeoff_cycle)]

            meal = generate_meal(
                rng=rng,
                meal_id=meal_id,
                meal_slot=meal_slot,
                tradeoff_type=tradeoff_type,
            )

            meals.append(meal)
            meal_id += 1

    return pd.DataFrame(meals)


def validate_meal_dataset(df: pd.DataFrame) -> None:
    """
    Validate that the generated meal dataset satisfies the research constraints.

    The key condition is that the dataset must not contain meals that are
    simultaneously cheap, nutritionally strong, and low waste.
    """

    expected_rows = len(MEAL_SLOTS) * N_MEALS_PER_SLOT

    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} meals, found {len(df)}.")

    slot_counts = df["meal_slot"].value_counts().to_dict()

    for slot in MEAL_SLOTS:
        if slot_counts.get(slot, 0) != N_MEALS_PER_SLOT:
            raise ValueError(f"Expected {N_MEALS_PER_SLOT} meals for {slot}.")

    # Invalid because it would create a dominant action type:
    # low cost + high nutrition + low waste.
    balanced_like_meals = df[
        (df["cost"] <= 3.50)
        & (df["nutrition_score"] >= 0.75)
        & (df["waste_score"] <= 0.25)
    ]

    if len(balanced_like_meals) > 0:
        raise ValueError("Dataset contains meals that are good at all objectives.")

    # Cheap meals should not also be nutritionally strong and low-waste.
    cheap_meals = df[df["cost"] <= 3.50]

    invalid_cheap_meals = cheap_meals[
        (cheap_meals["nutrition_score"] > 0.65)
        & (cheap_meals["waste_score"] < 0.60)
    ]

    if len(invalid_cheap_meals) > 0:
        raise ValueError("Some cheap meals are too nutritionally strong and low-waste.")

    # Nutrition-dense meals should be expensive.
    nutrition_dense_meals = df[df["nutrition_score"] >= 0.75]

    invalid_nutrition_meals = nutrition_dense_meals[
        nutrition_dense_meals["cost"] < 5.00
    ]

    if len(invalid_nutrition_meals) > 0:
        raise ValueError("Some nutrition-dense meals are not expensive enough.")

    # Low-waste meals should not also be both cheap and nutritionally strong.
    low_waste_meals = df[df["waste_score"] <= 0.25]

    invalid_low_waste_meals = low_waste_meals[
        (low_waste_meals["cost"] < 4.50)
        & (low_waste_meals["nutrition_score"] > 0.55)
    ]

    if len(invalid_low_waste_meals) > 0:
        raise ValueError("Some low-waste meals are too cheap and too nutritious.")

    print("Meal dataset validation passed.")


def save_meal_dataset(df: pd.DataFrame) -> None:
    """Save the generated meal dataset to CSV."""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved meal dataset to: {OUTPUT_PATH}")


if __name__ == "__main__":
    meals_df = generate_meal_dataset()
    validate_meal_dataset(meals_df)
    save_meal_dataset(meals_df)

    print()
    print(meals_df.head())

    print()
    print("Meal counts by slot and trade-off type:")
    print(meals_df.groupby(["meal_slot", "tradeoff_type"]).size())

    print()
    print("Summary statistics:")
    print(meals_df[["cost", "nutrition_score", "waste_score", "pantry_demand"]].describe())