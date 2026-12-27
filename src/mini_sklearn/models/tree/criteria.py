"""Impurity criteria for classification trees."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.exceptions import ShapeMismatchError


def _probabilities(y: ArrayLike) -> NDArray[np.float64]:
    """Return the relative frequency of each distinct label."""

    labels = np.asarray(y)
    if labels.ndim != 1 or labels.size == 0:
        raise ShapeMismatchError("Expected a non-empty 1D array of labels.")
    _, counts = np.unique(labels, return_counts=True)
    return counts.astype(np.float64) / labels.size


def gini(y: ArrayLike) -> float:
    """Calculate the Gini impurity of a node.

    Args:
        y: One-dimensional array of target labels.

    Returns:
        Gini impurity of the node.

    Raises:
        ShapeMismatchError: If y is empty or not one-dimensional.
    """

    p = _probabilities(y)
    return float(1 - np.sum(p**2))


def entropy(y: ArrayLike) -> float:
    """Calculate the Shannon entropy of a node.

    Args:
        y: One-dimensional array of target labels.

    Returns:
        Entropy of the node in bits.

    Raises:
        ShapeMismatchError: If y is empty or not one-dimensional.
    """

    p = _probabilities(y)
    return float(-np.sum(p * np.log2(p)))