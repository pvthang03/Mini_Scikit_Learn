"""Base class shared by feature scalers."""

from abc import abstractmethod
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.base import BaseEstimator
from mini_sklearn.mixins import ReprMixin, TransformerMixin


class BaseScaler(ReprMixin, TransformerMixin, BaseEstimator):
    """Abstract base class for feature scalers."""

    @abstractmethod
    def _fit(
        self, X: NDArray[np.float64], y: NDArray[Any] | None = None
    ) -> None:
        """Learn scaling parameters from data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Validated training samples.
        y : array-like or None, default=None
            Ignored.
        """

    @abstractmethod
    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Scale data using learned parameters.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Scaled samples.

        Raises
        ------
        NotFittedError
            If the scaler has not been fitted.
        ShapeMismatchError
            If X has an invalid shape or number of features.
        InvalidParameterError
            If X contains invalid values.
        """