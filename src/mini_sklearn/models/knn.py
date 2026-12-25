"""K-nearest neighbors classifier."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.base import BaseClassifier
from mini_sklearn.exceptions import InvalidParameterError
from mini_sklearn.mixins import ClassifierMixin, ReprMixin
from mini_sklearn.models.distances import DistanceFunc, resolve_metric


class KNN(ReprMixin, ClassifierMixin, BaseClassifier):
    """Classifier that votes among the k nearest training samples.

    Ties are resolved in favor of the smallest label in sorted order.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors that vote. Must be at least 1.
    metric : str or callable, default="euclidean"
        Metric name (``"euclidean"`` or ``"manhattan"``) or a custom distance
        function.

    Attributes
    ----------
    X_train_ : ndarray of shape (n_samples, n_features)
        Copy of the training samples.
    y_train_ : ndarray of shape (n_samples,)
        Copy of the training labels.
    classes_ : ndarray of shape (n_classes,)
        Sorted unique labels.

    Examples
    --------
    >>> model = KNN(n_neighbors=3)
    >>> labels = model.fit([[0], [1], [5], [6]], ["a", "a", "b", "b"]).predict([[2]])
    >>> labels.tolist()
    ['a']
    """

    _param_names = ("n_neighbors", "metric")

    def __init__(
        self, n_neighbors: int = 5, metric: str | DistanceFunc = "euclidean"
    ) -> None:
        """Store the model parameters."""
        super().__init__()
        self.n_neighbors = n_neighbors
        self.metric = metric

    @property
    def n_neighbors(self) -> int:
        """Number of neighbors that vote, always at least 1.

        Raises
        ------
        InvalidParameterError
            If the assigned value is not an integer greater than or equal to 1.
        """
        return self._n_neighbors

    @n_neighbors.setter
    def n_neighbors(self, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise InvalidParameterError("n_neighbors must be an integer >= 1")
        self._n_neighbors = value

    def _fit(self, X: NDArray[np.float64], y: NDArray[Any] | None) -> None:
        """Store a copy of the training data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Validated training samples.
        y : ndarray of shape (n_samples,)
            Validated training labels.

        Raises
        ------
        InvalidParameterError
            If ``n_neighbors`` exceeds the number of samples or the metric name is
            unknown.
        """
        assert y is not None
        if self.n_neighbors > X.shape[0]:
            raise InvalidParameterError(
                "n_neighbors must not exceed the number of samples"
            )
        resolve_metric(self.metric)
        self.X_train_ = X.copy()
        self.y_train_ = y.copy()
        self.classes_ = np.unique(y)

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        """Predict the label of each sample in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted labels.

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
        distance = resolve_metric(self.metric)
        D = distance(X_arr, self.X_train_)
        nearest = np.argsort(D, axis=1, kind="stable")[:, : self.n_neighbors]
        res = []
        for x in self.y_train_[nearest]:
            labels, counts = np.unique(x, return_counts=True)
            res.append(labels[np.argmax(counts)])
        return np.array(res)
