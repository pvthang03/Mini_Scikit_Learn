from .base_scaler import BaseScaler
import numpy as np


class MinMaxScaler(BaseScaler):
    """Scale each feature to a specified range using training data."""

    def __init__(self, feature_range=(0, 1)):
        """Initialize the MinMaxScaler.

        Args:
            feature_range: Desired feature range. Defaults to (0, 1).

        Raises:
            ValueError: If the lower bound is not less than the upper bound.
        """

        if feature_range[0] >= feature_range[1]:
            raise ValueError("Invalid feature range.")
        self._feature_range = feature_range

    def _fit(self, X, y=None):
        self._features = X.shape[1]
        self._min = np.min(X, axis = 0)
        self._max = np.max(X, axis = 0)
        self._range = self._max - self._min
        self._range[self._range == 0] = 1

    def transform(self, X):
        if not hasattr(self, "_range"):
            raise ValueError("Scaler has not been fitted.") # Để đại bữa sau sửa thành NotFitted
        if X.ndim != 2 or X.shape[1] != self._features:
            raise ValueError("The number of features is incorrect.") # Để đại bữa sau sửa thành ShapeMisMatch
        a, b = self._feature_range
        return a + (b - a) * (X - self._min) / self._range

    @property
    def data_min_(self):
        return self._min.copy()

    @property
    def data_max(self):
        return self._max.copy()

    @property
    def scale_(self):
        a, b = self._feature_range
        return (b - a) / self._range