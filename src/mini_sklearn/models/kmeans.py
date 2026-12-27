"""K-means clustering model."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.base import BaseEstimator
from mini_sklearn.exceptions import InvalidParameterError
from mini_sklearn.mixins import ReprMixin
from mini_sklearn.models.distances import euclidean


class KMeans(ReprMixin, BaseEstimator):
    """K-means clustering using Lloyd's algorithm.

    The initial centers are distinct training samples chosen at random. The
    result depends on this choice and may be a local optimum.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters.
    max_iter : int, default=300
        Maximum number of iterations.
    tol : float, default=1e-4
        Stop when the total squared movement of the centers is at most this
        value.
    random_state : int or None, default=None
        Seed for choosing the initial centers. Use an integer to obtain
        reproducible results.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Coordinates of the cluster centers.
    labels_ : ndarray of shape (n_samples,)
        Cluster index of each training sample.
    inertia_ : float
        Sum of squared distances from the samples to their closest center.
    n_iter_ : int
        Number of iterations performed.

    Examples
    --------
    >>> model = KMeans(n_clusters=2, random_state=0).fit([[0], [1], [5], [6]])
    >>> model.labels_.tolist()
    [0, 0, 1, 1]
    >>> model.inertia_
    1.0
    """

    _param_names = ("n_clusters", "max_iter", "tol", "random_state")

    def __init__(
        self,
        n_clusters: int = 8,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        """Store the model parameters."""
        super().__init__()
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _fit(self, X: NDArray[np.float64], y: NDArray[Any] | None) -> None:
        """Find the cluster centers.

        A cluster that loses all of its samples keeps its previous center.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Validated training samples.
        y : None
            Ignored. Present for consistency with the other estimators.

        Raises
        ------
        InvalidParameterError
            If ``n_clusters`` is not between 1 and the number of samples, or
            ``max_iter`` is less than 1.
        """
        if self.n_clusters < 1:
            raise InvalidParameterError(
                f"n_clusters must be >= 1, got {self.n_clusters}"
            )
        if self.n_clusters > X.shape[0]:
            raise InvalidParameterError(
                f"n_clusters={self.n_clusters} must not exceed the number of samples "
                f"({X.shape[0]})"
            )
        if self.max_iter < 1:
            raise InvalidParameterError(f"max_iter must be >= 1, got {self.max_iter}")
        rng = np.random.default_rng(self.random_state)
        start = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        centers = X[start].copy()
        for i in range(self.max_iter):
            D = euclidean(X, centers)
            labels = D.argmin(axis=1)
            new_centers = centers.copy()
            for j in range(self.n_clusters):
                points = X[labels == j]
                if len(points) > 0:
                    new_centers[j] = points.mean(axis=0)
            shift = ((new_centers - centers) ** 2).sum()
            centers = new_centers
            if shift <= self.tol:
                break
        D = euclidean(X, centers)
        self.cluster_centers_ = centers
        self.labels_ = D.argmin(axis=1)
        self.inertia_ = float((D.min(axis=1) ** 2).sum())
        self.n_iter_ = i + 1

    def predict(self, X: ArrayLike) -> NDArray[np.intp]:
        """Assign each sample in X to the closest cluster.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,)
            Index of the closest cluster for each sample.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        InvalidParameterError
            If X is not numeric or contains NaN or infinite values.
        ShapeMismatchError
            If X has an invalid shape or number of features.
        """
        X_arr = self._validate_X_predict(X)
        D = euclidean(X_arr, self.cluster_centers_)
        labels: NDArray[np.intp] = D.argmin(axis=1)
        return labels
