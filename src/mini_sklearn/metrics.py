"""Evaluation metrics for machine learning tasks."""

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
        
        target = pos_label if pos_label is not None else (
            1 if 1 in classes else classes[-1]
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
        
        target = pos_label if pos_label is not None else (
            1 if 1 in classes else classes[-1]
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