import numpy as np
import pytest

from mini_sklearn.exceptions import InvalidParameterError
from mini_sklearn.models.distances import euclidean, manhattan
from mini_sklearn.models.knn import KNN

X_TRAIN = [[0], [1], [5], [6]]
Y_TRAIN = ["a", "a", "b", "b"]


@pytest.mark.parametrize("distance, expected", [(euclidean, 5), (manhattan, 7)])
def test_distance(distance, expected):
    A = np.array([[0.0, 0.0]])
    B = np.array([[3.0, 4.0]])

    assert distance(A, B)[0, 0] == pytest.approx(expected)


def test_predict():
    model = KNN(n_neighbors=3).fit(X_TRAIN, Y_TRAIN)
    assert model.predict([[2.0], [5.5]]).tolist() == ["a", "b"]


def test_invalid_n_neighbors():
    with pytest.raises(InvalidParameterError):
        KNN(n_neighbors=0)
