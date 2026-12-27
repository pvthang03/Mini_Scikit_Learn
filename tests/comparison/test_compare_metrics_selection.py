import numpy as np
import pytest

from mini_sklearn.metrics import (
    ConfusionMatrix,
    accuracy_score,
    mean_squared_error,
    precision_score,
    recall_score,
)

sk_metrics = pytest.importorskip("sklearn.metrics")


def test_compare_binary_metrics_with_sklearn() -> None:
    y_true = np.array([1, 0, 1, 1, 0, 1, 0, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 1, 0, 0])

    assert accuracy_score(y_true, y_pred) == pytest.approx(
        sk_metrics.accuracy_score(y_true, y_pred)
    )
    assert precision_score(y_true, y_pred) == pytest.approx(
        sk_metrics.precision_score(y_true, y_pred)
    )
    assert recall_score(y_true, y_pred) == pytest.approx(
        sk_metrics.recall_score(y_true, y_pred)
    )


def test_compare_multiclass_and_confusion_matrix_with_sklearn() -> None:
    y_true = np.array(["a", "b", "c", "a", "b", "c", "a", "c"])
    y_pred = np.array(["a", "b", "b", "a", "c", "c", "a", "a"])

    assert precision_score(y_true, y_pred, average="macro") == pytest.approx(
        sk_metrics.precision_score(y_true, y_pred, average="macro")
    )
    assert recall_score(y_true, y_pred, average="macro") == pytest.approx(
        sk_metrics.recall_score(y_true, y_pred, average="macro")
    )

    cm = ConfusionMatrix.from_predictions(y_true, y_pred, labels=["a", "b", "c"])
    sk_cm = sk_metrics.confusion_matrix(y_true, y_pred, labels=["a", "b", "c"])

    np.testing.assert_array_equal(cm.matrix, sk_cm)


def test_compare_mse_with_sklearn() -> None:
    y_true = np.array([1.2, 2.5, 3.8, 4.1, 5.0])
    y_pred = np.array([1.0, 2.7, 3.5, 4.3, 4.8])

    assert mean_squared_error(y_true, y_pred) == pytest.approx(
        sk_metrics.mean_squared_error(y_true, y_pred)
    )
