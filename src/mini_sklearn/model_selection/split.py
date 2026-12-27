"""Data splitting utilities for training and evaluation."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.exceptions import InvalidParameterError, ShapeMismatchError


def train_test_split(
    X: ArrayLike,
    y: ArrayLike,
    *,
    test_size: float = 0.2,
    shuffle: bool = True,
    random_state: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[Any], NDArray[Any]]:
    """Split features X and targets y into train and test subsets.

    Args:
        X: Feature matrix of shape (n_samples, n_features).
        y: Target vector of shape (n_samples,).
        test_size: Fraction of samples in (0.0, 1.0) placed in the test set.
        shuffle: Whether to shuffle samples before splitting.
        random_state: Optional seed for reproducible shuffling.

    Returns:
        Tuple (X_train, X_test, y_train, y_test).

    Raises:
        InvalidParameterError: If X is non-numeric or test_size is out of range.
        ShapeMismatchError: If X is not 2D, y is not 1D, lengths differ, or
            fewer than 2 samples are provided.
    """
    try:
        X_arr = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as err:
        raise InvalidParameterError("X must be numeric") from err
    y_arr = np.asarray(y)

    if X_arr.ndim != 2:
        raise ShapeMismatchError("X must be a 2D array")
    if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
        raise ShapeMismatchError("y must be 1D with the same length as X")

    n_samples = X_arr.shape[0]
    if n_samples < 2:
        raise ShapeMismatchError("At least 2 samples are required to split")
    if isinstance(test_size, bool) or not (0.0 < test_size < 1.0):
        raise InvalidParameterError("test_size must be a float in (0, 1)")

    n_test = int(np.ceil(n_samples * test_size))
    if n_test < 1 or n_test >= n_samples:
        raise InvalidParameterError("test_size produces an empty train or test split")

    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return X_arr[train_idx], X_arr[test_idx], y_arr[train_idx], y_arr[test_idx]
