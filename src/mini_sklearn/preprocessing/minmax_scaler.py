"""Min-max scaling of numerical features."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base_scaler import BaseScaler


class MinMaxScaler(BaseScaler):
    """Scale each feature to a specified range using training data."""

    _param_names = ("feature_range",)

    def __init__(
        self, feature_range: tuple[float, float] = (0, 1)
    ) -> None:
        """Initialize the MinMaxScaler.

        Parameters
        ----------
        feature_range : tuple of two numbers, default=(0, 1)
            Desired range of transformed features.

        Raises
        ------
        ValueError
            If the lower bound is not less than the upper bound.
        """

        super().__init__()
        if feature_range[0] >= feature_range[1]:
            raise ValueError("Invalid feature range.")
        self.feature_range = feature_range

    def _fit(
        self, X: NDArray[np.float64], y: NDArray[Any] | None = None
    ) -> None:
        self._min = np.min(X, axis = 0)
        self._max = np.max(X, axis = 0)
        self._range = self._max - self._min
        self._range[self._range == 0] = 1

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        X = self._validate_X_predict(X)
        a, b = self.feature_range
        return a + (b - a) * (X - self._min) / self._range

    @property
    def data_min_(self) -> NDArray[np.float64]:
        """Return a copy of the training minimum of each feature."""

        return self._min.copy()

    @property
    def data_max_(self) -> NDArray[np.float64]:
        """Return a copy of the training maximum of each feature."""

        return self._max.copy()

    @property
    def scale_(self) -> NDArray[np.float64]:
        """Return the scaling factors of each feature."""

        a, b = self.feature_range
        return (b - a) / self._range