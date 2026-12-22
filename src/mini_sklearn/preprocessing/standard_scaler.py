from .base_scaler import BaseScaler
import numpy as np


class StandardScaler(BaseScaler):
    """Standardize features using the training mean and standard deviation."""

    def _fit(self, X, y=None):
        self._features = X.shape[1]
        self._mean = np.mean(X, axis = 0)
        self._std = np.std(X, axis = 0)
        self._std[self._std == 0] = 1

    def transform(self, X):
        if not hasattr(self, "_mean"):
            raise ValueError("Scaler has not been fitted.") # Để đại bữa sau sửa thành NotFitted
        if X.ndim != 2 or X.shape[1] != self._features:
            raise ValueError("The number of features is incorrect.") # Để đại bữa sau sửa thành ShapeMisMatch
        return (X - self._mean) / self._std

    @property
    def mean_(self):
        return self._mean.copy()

    @property
    def std_(self):
        return self._std.copy()