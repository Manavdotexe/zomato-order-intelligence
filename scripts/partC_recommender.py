
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from src.recommender import (
    ItemBasedCollaborativeFilter,
    calculate_sparsity,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_PATH = Path("data/interactions.csv")
REPORT_DIR = Path("reports")

RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGET_USERS = [1, 2, 3]
TOP_N = 5


# --------------------------------------------------
# Load and validate data
# --------------------------------------------------

def load_interactions():

    interactions = pd.read_csv(DATA_PATH)

    required_columns = [
        "user_id",
        "restaurant_id",
        "rating",
    ]

    missing = [
        column
        for column in required_columns
        if column not in interactions.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if interactions[required_columns].isna().any().any():
        raise ValueError(
            "Missing values found in interaction data."
        )

    if interactions.duplicated(
        subset=["user_id", "restaurant_id"]
    ).any():
        raise ValueError(
            "Duplicate user-restaurant pairs found."
        )

    print("INTERACTION DATA")
    print(f"Total ratings: {len(interactions)}")
    print(
        f"Unique users: {interactions['user_id'].nunique()}"
    )
    print(
        f"Unique restaurants: "
        f"{interactions['restaurant_id'].nunique()}"
    )

    return interactions


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate_recommender(interactions):

    # Random 80:20 split.
    train_data, test_data = train_test_split(
        interactions,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_data = train_data.reset_index(drop=True)
    test_data = test_data.reset_index(drop=True)

    print("\nTRAIN-TEST SPLIT")
    print(f"Training ratings: {len(train_data)}")
    print(f"Testing ratings: {len(test_data)}")

    # Fit using training ratings only.
    model = ItemBasedCollaborativeFilter(
        max_neighbors=10
    )

    model.fit(train_data)

    # Global mean baseline.
    global_predictions = np.full(
        len(test_data),
        model.global_mean,
    )

    # Item-based collaborative filtering predictions.
    item_predictions = model.predict(test_data)

    actual_ratings = test_data["rating"].to_numpy()

    baseline_rmse = np.sqrt(
        mean_squared_error(
            actual_ratings,
            global_predictions,
        )
    )

    item_rmse = np.sqrt(
        mean_squared_error(
            actual_ratings,
            item_predictions,
        )
    )

    print("\nMODEL EVALUATION")

    print(
        f"Global mean baseline RMSE: {baseline_rmse:.6f}"
    )

    print(
        f"Item-based CF RMSE:        {item_rmse:.6f}"
    )

    improvement = (
        (baseline_rmse - item_rmse)
        / baseline_rmse
        * 100
    )

    print(
        f"RMSE improvement:          {improvement:.2f}%"
    )

    # Save test predictions for reproducibility.
    predictions_df = test_data.copy()

    predictions_df["global_mean_prediction"] = (
        global_predictions
    )

    predictions_df["item_based_prediction"] = (
        item_predictions
    )

    predictions_df.to_csv(
        REPORT_DIR / "partC_recommender_predictions.csv",
        index=False,
    )

    return {
        "baseline_rmse": baseline_rmse,
        "item_rmse": item_rmse,
        "improvement_percent": improvement,
        "training_ratings": len(train_data),
        "testing_ratings": len(test_data),
    }


# --------------------------------------------------
# Final recommendations
# --------------------------------------------------

def generate_final_recommendations(interactions):

    print("\nFINAL RECOMMENDATIONS")

    # Refit on all available ratings for final recommendations.
    final_model = ItemBasedCollaborativeFilter(
        max_neighbors=10
    )

    final_model.fit(interactions)

    all_recommendations = []

    for user_id in TARGET_USERS:

        recommendations = final_model.recommend(
            user_id=user_id,
            all_interactions=interactions,
            top_n=TOP_N,
        )

        print(f"\nUser {user_id}")

        if not recommendations:
            print("No unrated restaurants available.")
            continue

        for rank, recommendation in enumerate(
            recommendations,
            start=1,
        ):

            print(
                f"{rank}. Restaurant "
                f"{recommendation['restaurant_id']} "
                f"| Predicted rating: "
                f"{recommendation['predicted_rating']:.6f}"
            )

            all_recommendations.append(
                {
                    "user_id": user_id,
                    "rank": rank,
                    "restaurant_id": recommendation[
                        "restaurant_id"
                    ],
                    "predicted_rating": recommendation[
                        "predicted_rating"
                    ],
                }
            )

    recommendations_df = pd.DataFrame(
        all_recommendations
    )

    recommendations_df.to_csv(
        REPORT_DIR / "partC_top_recommendations.csv",
        index=False,
    )

    return recommendations_df


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    interactions = load_interactions()

    # Calculate sparsity on the complete interaction dataset.
    sparsity_results = calculate_sparsity(
        interactions
    )

    print("\nINTERACTION MATRIX SPARSITY")

    for key, value in sparsity_results.items():

        if key == "sparsity":
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    # Run train-test evaluation.
    evaluation_results = evaluate_recommender(
        interactions
    )

    # Generate final recommendations using all ratings.
    recommendations = generate_final_recommendations(
        interactions
    )

    # Save combined evaluation metrics.
    metrics = {
        **sparsity_results,
        **evaluation_results,
    }

    metrics_df = pd.DataFrame([metrics])

    metrics_df.to_csv(
        REPORT_DIR / "partC_recommender_metrics.csv",
        index=False,
    )

    print("\nOUTPUT FILES")

    print(
        "reports/partC_recommender_metrics.csv"
    )

    print(
        "reports/partC_recommender_predictions.csv"
    )

    print(
        "reports/partC_top_recommendations.csv"
    )

    print("\nRecommendation system completed successfully.")


if __name__ == "__main__":
    main()
