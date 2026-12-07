
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity


class ItemBasedCollaborativeFilter:
    """
    Item-based collaborative filtering using:
    - User mean-centred ratings
    - Item-item cosine similarity
    - Top 10 positive-similarity neighbours
    """

    def __init__(self, max_neighbors=10):
        self.max_neighbors = max_neighbors

        self.user_item_matrix = None
        self.centered_matrix = None
        self.similarity_matrix = None

        self.user_means = None
        self.global_mean = None

        self.user_ids = None
        self.restaurant_ids = None

    def fit(self, interactions):
        """Fit the recommender using the supplied training ratings."""

        required_columns = {
            "user_id",
            "restaurant_id",
            "rating",
        }

        missing = required_columns - set(interactions.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

        data = interactions[
            ["user_id", "restaurant_id", "rating"]
        ].copy()

        if data.empty:
            raise ValueError("Cannot fit on an empty dataset.")

        if data.duplicated(
            subset=["user_id", "restaurant_id"]
        ).any():
            raise ValueError(
                "Duplicate user-restaurant ratings found. "
                "Resolve duplicates before fitting."
            )

        if data["rating"].isna().any():
            raise ValueError("Missing ratings found.")

        self.global_mean = float(data["rating"].mean())

        # Create the user-restaurant rating matrix.
        self.user_item_matrix = data.pivot(
            index="user_id",
            columns="restaurant_id",
            values="rating",
        )

        self.user_ids = sorted(
            self.user_item_matrix.index.tolist()
        )

        self.restaurant_ids = sorted(
            self.user_item_matrix.columns.tolist()
        )

        # Calculate each user's average rating using training data.
        self.user_means = self.user_item_matrix.mean(axis=1)

        # Mean-centre ratings.
        # Unrated restaurants are represented by zero after centring.
        self.centered_matrix = (
            self.user_item_matrix
            .sub(self.user_means, axis=0)
            .fillna(0)
        )

        # Calculate cosine similarity between restaurant columns.
        similarity = cosine_similarity(
            self.centered_matrix.T
        )

        self.similarity_matrix = pd.DataFrame(
            similarity,
            index=self.restaurant_ids,
            columns=self.restaurant_ids,
        )

        return self

    def predict_one(self, user_id, restaurant_id):
        """
        Predict a user's rating for one restaurant.

        Uses at most 10 positively similar restaurants.
        Ties are resolved by smaller restaurant_id.
        """

        # If the user has no training ratings, use global mean.
        if user_id not in self.user_means.index:
            return self.global_mean

        user_mean = float(self.user_means.loc[user_id])

        # If the target restaurant is unknown, use user mean.
        if restaurant_id not in self.similarity_matrix.columns:
            return user_mean

        user_ratings = self.user_item_matrix.loc[user_id].dropna()

        candidates = []

        for rated_restaurant_id, rating in user_ratings.items():

            if rated_restaurant_id == restaurant_id:
                continue

            similarity = float(
                self.similarity_matrix.loc[
                    restaurant_id,
                    rated_restaurant_id,
                ]
            )

            # Only positively similar neighbours are considered.
            if similarity > 0:
                centered_rating = float(rating) - user_mean

                candidates.append(
                    (
                        similarity,
                        rated_restaurant_id,
                        centered_rating,
                    )
                )

        # Highest similarity first.
        # Smaller restaurant ID breaks similarity ties.
        candidates.sort(
            key=lambda item: (
                -item[0],
                item[1],
            )
        )

        neighbours = candidates[:self.max_neighbors]

        # No positive-similarity neighbours: use user mean.
        if not neighbours:
            return user_mean

        numerator = sum(
            similarity * centered_rating
            for similarity, _, centered_rating in neighbours
        )

        denominator = sum(
            abs(similarity)
            for similarity, _, _ in neighbours
        )

        if denominator == 0:
            return user_mean

        prediction = user_mean + numerator / denominator

        return float(prediction)

    def predict(self, test_interactions):
        """Predict ratings for a DataFrame of user-restaurant pairs."""

        predictions = []

        for row in test_interactions.itertuples(index=False):

            prediction = self.predict_one(
                row.user_id,
                row.restaurant_id,
            )

            predictions.append(prediction)

        return np.array(predictions)

    def recommend(self, user_id, all_interactions, top_n=5):
        """
        Recommend restaurants not rated by the user anywhere
        in the supplied complete interactions dataset.

        Predictions are rounded to six decimal places before
        sorting. Restaurant ID breaks rating ties.
        """

        user_history = all_interactions.loc[
            all_interactions["user_id"] == user_id,
            "restaurant_id",
        ]

        rated_restaurants = set(user_history.tolist())

        candidates = []

        for restaurant_id in self.restaurant_ids:

            if restaurant_id in rated_restaurants:
                continue

            predicted_rating = self.predict_one(
                user_id,
                restaurant_id,
            )

            rounded_rating = round(
                predicted_rating,
                6,
            )

            candidates.append(
                {
                    "user_id": user_id,
                    "restaurant_id": restaurant_id,
                    "predicted_rating": rounded_rating,
                }
            )

        # Highest rounded prediction first.
        # Smaller restaurant ID breaks rating ties.
        candidates.sort(
            key=lambda item: (
                -item["predicted_rating"],
                item["restaurant_id"],
            )
        )

        return candidates[:top_n]


def calculate_sparsity(interactions):
    """Calculate user-restaurant matrix sparsity."""

    number_of_users = interactions["user_id"].nunique()
    number_of_restaurants = interactions["restaurant_id"].nunique()
    observed_ratings = len(interactions)

    total_possible_ratings = (
        number_of_users * number_of_restaurants
    )

    sparsity = (
        1 - observed_ratings / total_possible_ratings
    )

    return {
        "number_of_users": number_of_users,
        "number_of_restaurants": number_of_restaurants,
        "observed_ratings": observed_ratings,
        "possible_ratings": total_possible_ratings,
        "sparsity": sparsity,
    }
