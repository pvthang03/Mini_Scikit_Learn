from .base_scaler import BaseScaler
import numpy as np


class StandardScaler(BaseScaler):
    """Standardize features using the training mean and standard deviation."""

    def _fit(self, X, y=None):
        self._mean = np.mean(X, axis = 0)
        self._std = np.std(X, axis = 0)
        self._std[self._std == 0] = 1

    def transform(self, X):
        X = self._validate_X_predict(X)
        return (X - self._mean) / self._std

    @property
    def mean_(self):
        return self._mean.copy()

    @property
    def std_(self):
        return self._std.copy()
    
    @property
    def scale_(self):
        return self._std.copy()