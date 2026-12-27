import numpy as np
import pytest

from mini_sklearn.exceptions import InvalidParameterError, ShapeMismatchError
from mini_sklearn.metrics import (
    ConfusionMatrix,
    accuracy_score,
    mean_squared_error,
    precision_score,
    recall_score,
)


@pytest.mark.parametrize(
    "y_true, y_pred, expected",
    [
        ([1, 0, 1, 1], [1, 0, 1, 1], 1.0),
        ([1, 0, 1, 0], [0, 1, 0, 1], 0.0),
        (["a", "b", "a", "c"], ["a", "b", "b", "c"], 0.75),
    ],
)
def test_accuracy_score(
    y_true: list[object], y_pred: list[object], expected: float
) -> None:
    assert accuracy_score(y_true, y_pred) == pytest.approx(expected)


def test_precision_and_recall_binary() -> None:
    y_true = [1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 1, 0, 1, 0]

    assert precision_score(y_true, y_pred) == pytest.approx(2.0 / 3.0)
    assert recall_score(y_true, y_pred) == pytest.approx(2.0 / 3.0)

    assert precision_score([1, 0], [0, 0]) == 0.0
    assert recall_score([0, 0], [0, 0], pos_label=1) == 0.0


def test_precision_and_recall_macro_multiclass() -> None:
    y_true = ["a", "a", "b", "b", "c", "c"]
    y_pred = ["a", "b", "b", "b", "c", "a"]

    expected_precision = (0.5 + 2.0 / 3.0 + 1.0) / 3.0
    expected_recall = (0.5 + 1.0 + 0.5) / 3.0

    assert precision_score(y_true, y_pred, average="macro") == pytest.approx(
        expected_precision
    )
    assert recall_score(y_true, y_pred, average="macro") == pytest.approx(
        expected_recall
    )

    with pytest.raises(InvalidParameterError):
        precision_score(y_true, y_pred, average="binary")

    with pytest.raises(InvalidParameterError):
        recall_score(y_true, y_pred, average="unknown")


@pytest.mark.parametrize(
    "y_true, y_pred, expected",
    [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 0.0),
        ([1.0, 2.0, 3.0], [2.0, 4.0, 6.0], (1.0 + 4.0 + 9.0) / 3.0),
    ],
)
def test_mean_squared_error(
    y_true: list[float], y_pred: list[float], expected: float
) -> None:
    assert mean_squared_error(y_true, y_pred) == pytest.approx(expected)


def test_metrics_validation_errors() -> None:
    with pytest.raises(ShapeMismatchError):
        accuracy_score([1, 2], [1])

    with pytest.raises(ShapeMismatchError):
        accuracy_score([], [])

    with pytest.raises(ShapeMismatchError):
        accuracy_score([[1, 2]], [[1, 2]])

    with pytest.raises(InvalidParameterError):
        mean_squared_error([1.0, np.nan], [1.0, 2.0])

    with pytest.raises(InvalidParameterError):
        mean_squared_error(["a", "b"], ["a", "b"])


def test_confusion_matrix_and_addition() -> None:
    cm1 = ConfusionMatrix.from_predictions([0, 0, 1, 1], [0, 1, 1, 1], labels=[0, 1])
    cm2 = ConfusionMatrix.from_predictions([0, 1, 1, 0], [0, 0, 1, 0], labels=[0, 1])

    mat = cm1.matrix
    mat[0, 0] = 999
    assert cm1.matrix[0, 0] == 1

    total = cm1 + cm2

    np.testing.assert_array_equal(total.matrix, [[3, 1], [1, 3]])
    assert total == ConfusionMatrix([[3, 1], [1, 3]], labels=[0, 1])
    assert total.labels == (0, 1)

    with pytest.raises(ShapeMismatchError):
        _ = cm1 + ConfusionMatrix([[1, 0], [0, 1]], labels=["a", "b"])


def test_confusion_matrix_validation_errors() -> None:
    with pytest.raises(ShapeMismatchError):
        ConfusionMatrix([[1, 2, 3], [4, 5, 6]], labels=[0, 1])

    with pytest.raises(InvalidParameterError):
        ConfusionMatrix([[1, -1], [0, 2]], labels=[0, 1])

    with pytest.raises(ShapeMismatchError):
        ConfusionMatrix([[1, 0], [0, 1]], labels=[0])

    with pytest.raises(InvalidParameterError):
        ConfusionMatrix([[1, 0], [0, 1]], labels=[0, 0])
