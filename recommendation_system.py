"""Recomendador colaborativo basado en vecinos cercanos de usuarios."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


REQUIRED_COLUMNS = {"user_id", "product_id", "rating"}


def _prepare_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    missing_columns = REQUIRED_COLUMNS.difference(ratings.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Faltan columnas requeridas en el CSV: {missing}")
    if ratings.empty:
        raise ValueError("El archivo de calificaciones no contiene registros.")

    data = ratings[["user_id", "product_id", "rating"]].copy()
    if data[["user_id", "product_id"]].isna().any().any():
        raise ValueError("Las columnas user_id y product_id no pueden estar vacías.")

    try:
        data["rating"] = pd.to_numeric(data["rating"], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("La columna rating debe contener valores numéricos.") from error
    if not np.isfinite(data["rating"].to_numpy(dtype=float)).all():
        raise ValueError("La columna rating debe contener valores numéricos finitos.")

    return (
        data.groupby(["user_id", "product_id"], as_index=False, sort=False)["rating"]
        .mean()
    )


class KNNRecommender:
    """Recomienda productos no vistos a partir de usuarios similares."""

    def __init__(self, n_neighbors: int = 10) -> None:
        if not isinstance(n_neighbors, int) or isinstance(n_neighbors, bool):
            raise ValueError("n_neighbors debe ser un entero positivo.")
        if n_neighbors < 1:
            raise ValueError("n_neighbors debe ser un entero positivo.")

        self.n_neighbors = n_neighbors
        self._is_fitted = False

    def fit(self, ratings: pd.DataFrame) -> KNNRecommender:
        data = _prepare_ratings(ratings)
        self.users = pd.Index(data["user_id"].drop_duplicates())
        self.products = pd.Index(data["product_id"].drop_duplicates())
        user_indices = self.users.get_indexer(data["user_id"])
        product_indices = self.products.get_indexer(data["product_id"])
        shape = (len(self.users), len(self.products))

        self.rating_matrix = csr_matrix(
            (
                data["rating"].to_numpy(dtype=float),
                (user_indices, product_indices),
            ),
            shape=shape,
        )
        self.interaction_matrix = csr_matrix(
            (np.ones(len(data)), (user_indices, product_indices)),
            shape=shape,
        )
        self.model = NearestNeighbors(metric="cosine", algorithm="brute")
        self.model.fit(self.rating_matrix)
        self._is_fitted = True
        return self

    def recommend(self, user_id: object, n_recommendations: int = 5) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("El recomendador debe entrenarse antes de recomendar.")
        if (
            not isinstance(n_recommendations, int)
            or isinstance(n_recommendations, bool)
            or n_recommendations < 1
        ):
            raise ValueError("n_recommendations debe ser un entero positivo.")

        user_index = self.users.get_indexer([user_id])[0]
        if user_index == -1:
            raise ValueError(f"El usuario {user_id!r} no aparece en los datos de entrenamiento.")

        neighbor_count = min(self.n_neighbors + 1, len(self.users))
        distances, indices = self.model.kneighbors(
            self.rating_matrix[user_index], n_neighbors=neighbor_count
        )
        neighbors = [
            (index, 1.0 - distance)
            for index, distance in zip(indices[0], distances[0])
            if index != user_index and 1.0 - distance > 0
        ][: self.n_neighbors]
        if not neighbors:
            return pd.DataFrame(columns=["product_id", "score"])

        neighbor_indices = [index for index, _ in neighbors]
        similarities = [similarity for _, similarity in neighbors]
        weights = csr_matrix(
            (similarities, ([0] * len(neighbors), neighbor_indices)),
            shape=(1, len(self.users)),
        )
        weighted_ratings = weights.dot(self.rating_matrix).toarray().ravel()
        weighted_counts = weights.dot(self.interaction_matrix).toarray().ravel()
        scores = np.divide(
            weighted_ratings,
            weighted_counts,
            out=np.zeros_like(weighted_ratings),
            where=weighted_counts > 0,
        )

        unseen = (self.interaction_matrix[user_index].toarray().ravel() == 0) & (
            weighted_counts > 0
        )
        candidates = pd.DataFrame(
            {"product_id": self.products[unseen], "score": scores[unseen]}
        )
        return candidates.sort_values(
            "score", ascending=False, kind="stable"
        ).head(n_recommendations).reset_index(drop=True)


def evaluate_model(
    ratings: pd.DataFrame,
    n_neighbors: int = 10,
    k: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, float | int]:
    """Evalúa Precision@K y Recall@K con interacciones ocultas por usuario."""
    if not 0 < test_size < 1:
        raise ValueError("test_size debe estar entre 0 y 1, sin incluirlos.")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k debe ser un entero positivo.")

    data = _prepare_ratings(ratings)
    rng = np.random.default_rng(random_state)
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, user_ratings in data.groupby("user_id", sort=False):
        if len(user_ratings) < 2:
            train_parts.append(user_ratings)
            continue

        test_count = min(
            len(user_ratings) - 1,
            max(1, int(round(len(user_ratings) * test_size))),
        )
        test_indices = rng.choice(len(user_ratings), size=test_count, replace=False)
        test_mask = np.zeros(len(user_ratings), dtype=bool)
        test_mask[test_indices] = True
        train_parts.append(user_ratings.iloc[~test_mask])
        test_parts.append(user_ratings.iloc[test_mask])

    if not test_parts:
        raise ValueError(
            "No hay suficientes interacciones para evaluar: cada usuario evaluado "
            "debe tener al menos dos productos."
        )

    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)
    recommender = KNNRecommender(n_neighbors).fit(train)

    precision_sum = 0.0
    recall_sum = 0.0
    evaluated_users = 0
    for user_id, relevant_rows in test.groupby("user_id", sort=False):
        recommendations = recommender.recommend(user_id, k)["product_id"]
        relevant_products = set(relevant_rows["product_id"])
        hits = len(set(recommendations).intersection(relevant_products))
        precision_sum += hits / k
        recall_sum += hits / len(relevant_products)
        evaluated_users += 1

    return {
        f"precision_at_{k}": precision_sum / evaluated_users,
        f"recall_at_{k}": recall_sum / evaluated_users,
        "evaluated_users": evaluated_users,
        "training_interactions": len(train),
        "test_interactions": len(test),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Entrena y evalúa un recomendador de productos basado en KNN."
    )
    parser.add_argument("csv_path", nargs="?", default="products.csv")
    parser.add_argument("--user-id", required=True, help="ID del usuario a recomendar.")
    parser.add_argument("--neighbors", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args(argv)

    ratings = pd.read_csv(
        args.csv_path, dtype={"user_id": str, "product_id": str}
    )
    metrics = evaluate_model(
        ratings,
        n_neighbors=args.neighbors,
        k=args.top_k,
        test_size=args.test_size,
    )
    print(
        f"Evaluación: Precision@{args.top_k}={metrics[f'precision_at_{args.top_k}']:.3f}, "
        f"Recall@{args.top_k}={metrics[f'recall_at_{args.top_k}']:.3f} "
        f"({metrics['evaluated_users']} usuarios)"
    )

    recommender = KNNRecommender(args.neighbors).fit(ratings)
    recommendations = recommender.recommend(args.user_id, args.top_k)
    if recommendations.empty:
        print(f"No se encontraron recomendaciones para el usuario {args.user_id}.")
    else:
        print(f"\nProductos recomendados para {args.user_id}:")
        print(recommendations.to_string(index=False))


if __name__ == "__main__":
    main()
