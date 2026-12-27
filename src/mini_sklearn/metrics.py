"""Evaluation metrics for machine learning tasks."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.exceptions import InvalidParameterError, ShapeMismatchError


def _validate_targets(
    y_true: ArrayLike, y_pred: ArrayLike
) -> tuple[NDArray[Any], NDArray[Any]]:
    """Convert and validate a pair of 1D target and prediction arrays."""
    t = np.asarray(y_true)
    p = np.asarray(y_pred)
    if t.ndim != 1 or p.ndim != 1:
        raise ShapeMismatchError("y_true and y_pred must be 1D arrays")
    if t.size == 0:
        raise ShapeMismatchError("y_true and y_pred must not be empty")
    if t.shape != p.shape:
        raise ShapeMismatchError("y_true and y_pred must have the same length")
    return t, p


def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Calculate accuracy.

    Args:
        y_true: Ground-truth labels shape (n_samples,).
        y_pred: Prediction labels shape (n_samples,).

    Returns:
        Accuracy score within range of [0.0, 1.0].

    Raises:
        ShapeMismatchError: If y_true and y_pred are not 1D, empty,
        or have different shapes.
    """
    t, p = _validate_targets(y_true, y_pred)
    return float(np.mean(t == p))


def mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute mean squared error for regression.

    Args:
        y_true: Ground-truth numeric values of shape (n_samples,).
        y_pred: Predicted numeric values of shape (n_samples,).

    Returns:
        Non-negative mean squared error.

    Raises:
        ShapeMismatchError: If shapes are invalid or mismatched.
        InvalidParameterError: If values are non-numeric or contain NaN/inf.
    """
    t_raw, p_raw = _validate_targets(y_true, y_pred)

    try:
        t = np.asarray(t_raw, dtype=np.float64)
        p = np.asarray(p_raw, dtype=np.float64)
    except (TypeError, ValueError) as err:
        raise InvalidParameterError("y_true and y_pred must be numeric") from err

    if not (np.isfinite(t).all() and np.isfinite(p).all()):
        raise InvalidParameterError("Inputs must not contain NaN or inf")

    return float(np.mean((t - p) ** 2))


def _counts_for_label(
    y_true: NDArray[Any], y_pred: NDArray[Any], label: Any
) -> tuple[int, int, int]:
    """Count True Positive, False Positive, and False Negative."""
    is_true = y_true == label
    is_pred = y_pred == label

    true_positive = int(np.sum(is_true & is_pred))
    false_positive = int(np.sum((~is_true) & is_pred))
    false_negative = int(np.sum(is_true & (~is_pred)))

    return true_positive, false_positive, false_negative


def precision_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = None,
    average: str = "binary",
) -> float:
    """Compute precision TP / (TP + FP) for binary or multiclass labels.

    Args:
        y_true: Ground-truth labels of shape (n_samples,).
        y_pred: Predicted labels of shape (n_samples,).
        pos_label: Positive class when average="binary". Defaults to 1 if
            present, otherwise the largest sorted class.
        average: "binary" for 2-class tasks or "macro" for multiclass tasks.

    Returns:
        Precision score in [0.0, 1.0]. Returns 0.0 when TP + FP == 0.

    Raises:
        ShapeMismatchError: If shapes are invalid or mismatched.
        InvalidParameterError: If average is unknown or "binary" is used on
            more than 2 classes.
    """
    t, p = _validate_targets(y_true, y_pred)
    classes = np.unique(np.concatenate([t, p]))

    if average == "binary":
        if len(classes) > 2:
            raise InvalidParameterError(
                "Multiclass labels detected; use average='macro'"
            )

        target = (
            pos_label if pos_label is not None else (1 if 1 in classes else classes[-1])
        )

        tp, fp, _ = _counts_for_label(t, p, target)
        return 0.0 if (tp + fp) == 0 else tp / (tp + fp)

    if average == "macro":
        scores = []

        for cls in classes:
            tp, fp, _ = _counts_for_label(t, p, cls)
            scores.append(0.0 if (tp + fp) == 0 else tp / (tp + fp))

        return float(np.mean(scores))

    raise InvalidParameterError(f"Unknown average mode: {average!r}")


def recall_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = None,
    average: str = "binary",
) -> float:
    """Compute recall TP / (TP + FN) for binary or multiclass labels.

    Args:
        y_true: Ground-truth labels of shape (n_samples,).
        y_pred: Predicted labels of shape (n_samples,).
        pos_label: Positive class when average="binary". Defaults to 1 if
            present, otherwise the largest sorted class.
        average: "binary" for 2-class tasks or "macro" for multiclass tasks.

    Returns:
        Recall score in [0.0, 1.0]. Returns 0.0 when TP + FN == 0.

    Raises:
        ShapeMismatchError: If shapes are invalid or mismatched.
        InvalidParameterError: If average is unknown or "binary" is used on
            more than 2 classes.
    """
    t, p = _validate_targets(y_true, y_pred)
    classes = np.unique(np.concatenate([t, p]))

    if average == "binary":
        if len(classes) > 2:
            raise InvalidParameterError(
                "Multiclass labels detected; use average='macro'"
            )

        target = (
            pos_label if pos_label is not None else (1 if 1 in classes else classes[-1])
        )

        tp, _, fn = _counts_for_label(t, p, target)
        return 0.0 if (tp + fn) == 0 else tp / (tp + fn)

    if average == "macro":
        scores = []

        for cls in classes:
            tp, _, fn = _counts_for_label(t, p, cls)
            scores.append(0.0 if (tp + fn) == 0 else tp / (tp + fn))

        return float(np.mean(scores))

    raise InvalidParameterError(f"Unknown average mode: {average!r}")


class ConfusionMatrix:
    """Confusion matrix with addition to combine counts across folds.

    Rows represent true labels and columns represent predicted labels.

    Attributes:
        matrix: Defensive copy of the (n_classes, n_classes) count array.
        labels: Immutable tuple of ordered class labels.
    """

    def __init__(self, matrix: ArrayLike, labels: Sequence[Any]) -> None:
        """Validate and store a defensive copy of the matrix and labels.

        Args:
            matrix: Square 2D array of non-negative integer counts.
            labels: Ordered sequence of unique class labels.

        Raises:
            ShapeMismatchError: If matrix is not non-empty square 2D or does
                not match the number of labels.
            InvalidParameterError: If counts are negative or labels repeat.
        """
        arr = np.asarray(matrix, dtype=np.int64)

        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
            raise ShapeMismatchError("matrix must be a non-empty square 2D array")

        if np.any(arr < 0):
            raise InvalidParameterError("matrix counts must be non-negative")

        label_tuple = tuple(labels)
        if len(label_tuple) != arr.shape[0]:
            raise ShapeMismatchError("labels length must match matrix dimensions")

        if len(set(label_tuple)) != len(label_tuple):
            raise InvalidParameterError("labels must be unique")

        self._matrix: NDArray[np.int64] = arr.copy()
        self._labels: tuple[Any, ...] = label_tuple

    @classmethod
    def from_predictions(
        cls,
        y_true: ArrayLike,
        y_pred: ArrayLike,
        labels: Sequence[Any] | None = None,
    ) -> "ConfusionMatrix":
        """Build a ConfusionMatrix from ground-truth and predicted labels.

        Args:
            y_true: Ground-truth labels of shape (n_samples,).
            y_pred: Predicted labels of shape (n_samples,).
            labels: Optional explicit label ordering. If None, uses sorted
                unique labels across y_true and y_pred.

        Returns:
            Computed ConfusionMatrix instance.

        Raises:
            ShapeMismatchError: If y_true and y_pred have invalid shapes.
            InvalidParameterError: If an empty labels sequence is given.
        """
        t, p = _validate_targets(y_true, y_pred)

        if labels is None:
            ordered_labels: list[Any] = np.unique(np.concatenate([t, p])).tolist()
        else:
            ordered_labels = list(labels)
            if not ordered_labels:
                raise InvalidParameterError("labels must not be empty")

        index = {label: i for i, label in enumerate(ordered_labels)}
        size = len(ordered_labels)
        counts = np.zeros((size, size), dtype=np.int64)

        for yt, yp in zip(t.tolist(), p.tolist(), strict=True):
            if yt in index and yp in index:
                counts[index[yt], index[yp]] += 1

        return cls(counts, ordered_labels)

    @property
    def matrix(self) -> NDArray[np.int64]:
        """Return a defensive copy of the confusion count matrix."""
        return self._matrix.copy()

    @property
    def labels(self) -> tuple[Any, ...]:
        """Return the ordered class labels."""
        return self._labels

    def __add__(self, other: object) -> "ConfusionMatrix":
        """Add two confusion matrices that share the same ordered labels.

        Args:
            other: Another ConfusionMatrix to sum element-wise.

        Returns:
            New ConfusionMatrix with summed counts.

        Raises:
            ShapeMismatchError: If the two matrices have different labels.
        """
        if not isinstance(other, ConfusionMatrix):
            return NotImplemented

        if self._labels != other._labels:
            raise ShapeMismatchError(
                "Cannot add ConfusionMatrix objects with different labels"
            )

        return ConfusionMatrix(self._matrix + other._matrix, self._labels)

    def __eq__(self, other: object) -> bool:
        """Compare two confusion matrices by labels and cell counts.

        Args:
            other: Object to compare against.

        Returns:
            True if labels and counts are identical.
        """
        if not isinstance(other, ConfusionMatrix):
            return NotImplemented

        return self._labels == other._labels and bool(
            np.array_equal(self._matrix, other._matrix)
        )

    def __repr__(self) -> str:
        """Return a readable string representation."""
        return (
            f"ConfusionMatrix(labels={self._labels!r}, "
            f"matrix={self._matrix.tolist()!r})"
        )
