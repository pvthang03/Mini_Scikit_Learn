"""Distance functions used by the models.

All functions share one signature, so they can be swapped freely
(Strategy pattern).
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from mini_sklearn.exceptions import InvalidParameterError

FloatArray = NDArray[np.float64]
DistanceFunc = Callable[[FloatArray, FloatArray], FloatArray]


def euclidean(A: FloatArray, B: FloatArray) -> FloatArray:
    """Compute the pairwise Euclidean distances between two sets of points.

    Parameters
    ----------
    A : ndarray of shape (n_a, n_features)
        First set of points.
    B : ndarray of shape (n_b, n_features)
        Second set of points.

    Returns
    -------
    ndarray of shape (n_a, n_b)
        Distance from each point in A to each point in B.
    """
    diff = A[:, None, :] - B[None, :, :]
    result: FloatArray = np.sqrt((diff**2).sum(axis=2))
    return result


def manhattan(A: FloatArray, B: FloatArray) -> FloatArray:
    """Compute the pairwise Manhattan distances between two sets of points.

    Parameters
    ----------
    A : ndarray of shape (n_a, n_features)
        First set of points.
    B : ndarray of shape (n_b, n_features)
        Second set of points.

    Returns
    -------
    ndarray of shape (n_a, n_b)
        Distance from each point in A to each point in B.
    """
    diff = A[:, None, :] - B[None, :, :]
    result: FloatArray = np.abs(diff).sum(axis=2)
    return result


_METRICS = {"euclidean": euclidean, "manhattan": manhattan}


def resolve_metric(metric: str | DistanceFunc) -> DistanceFunc:
    """Return the distance function for a given metric.

    Parameters
    ----------
    metric : str or callable
        Name of a built-in metric (``"euclidean"`` or ``"manhattan"``) or a
        custom distance function, which is returned unchanged.

    Returns
    -------
    callable
        The corresponding distance function.

    Raises
    ------
    InvalidParameterError
        If the metric name is unknown.
    """
    if callable(metric):
        return metric
    if metric in _METRICS:
        return _METRICS[metric]
    raise InvalidParameterError(f"Unknown metric: {metric}")
