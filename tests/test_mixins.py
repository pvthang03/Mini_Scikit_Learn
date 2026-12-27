"""Tests for the mixins."""

import pytest

from mini_sklearn.models.knn import KNN


def test_repr() -> None:
    model = KNN(n_neighbors=3)

    assert repr(model) == "KNN(n_neighbors=3, metric='euclidean')"


def test_score() -> None:
    X = [[0.0], [1.0], [5.0], [6.0]]
    model = KNN(n_neighbors=1).fit(X, ["a", "a", "b", "b"])

    result = model.score(X, ["a", "a", "b", "a"])

    assert result == pytest.approx(0.75)
