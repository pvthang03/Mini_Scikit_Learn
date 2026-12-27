"""Standard scaling of numerical features."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base_scaler import BaseScaler


class StandardScaler(BaseScaler):
    """Standardize features using the training mean and standard deviation."""

    def _fit(
        self, X: NDArray[np.float64], y: NDArray[Any] | None = None
    ) -> None:
        """Learn the mean and standard deviation of each feature.

        Args:
            X: Validated training samples of shape (n_samples, n_features).
            y: Ignored.
        """

        self._mean = np.mean(X, axis = 0)
        self._std = np.std(X, axis = 0)
        self._std[self._std == 0] = 1

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Standardize features using the training mean and standard deviation.

        Args:
            X: Input samples of shape (n_samples, n_features).

        Returns:
            Standardized samples with the same shape as X.

        Raises:
            NotFittedError: If the scaler has not been fitted.
            ShapeMismatchError: If X has an invalid shape or number of features.
            InvalidParameterError: If X contains invalid values.
        """

        X = self._validate_X_predict(X)
        return (X - self._mean) / self._std

    @property
    def mean_(self) -> NDArray[np.float64]:
        """Return a copy of the training mean of each feature."""

        return self._mean.copy()

    @property
    def std_(self) -> NDArray[np.float64]:
        """Return the training standard deviations, with zeros replaced by one."""

        return self._std.copy()
    
    @property
    def scale_(self) -> NDArray[np.float64]:
        """Return a copy of the scaling factors used for standardization."""

        return self._std.copy()