"""Linear regression model."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.base import BaseRegressor
from mini_sklearn.mixins import ReprMixin


class LinearRegression(ReprMixin, BaseRegressor):
    """Ordinary least squares linear regression.

    The model ``y = X @ coef_ + intercept_`` is fitted by minimizing the sum of
    squared errors.

    Args:
        fit_intercept: Whether to estimate an intercept. If False, the intercept is
            zero. Defaults to True.

    Attributes:
        coef_: Estimated coefficients, shape (n_features,).
        intercept_: Estimated intercept.

    Examples:
        >>> model = LinearRegression().fit([[1], [2], [3]], [3, 5, 7])
        >>> model.predict([[10]]).round(2)
        array([21.])
    """

    _param_names = ("fit_intercept",)

    def __init__(self, fit_intercept: bool = True) -> None:
        """Store the model parameters."""
        super().__init__()
        self.fit_intercept = fit_intercept

    def _fit(self, X: NDArray[np.float64], y: NDArray[Any] | None) -> None:
        """Estimate the coefficients and the intercept.

        Args:
            X: Validated training samples, shape (n_samples, n_features).
            y: Validated target values, shape (n_samples,).
        """
        assert y is not None
        if self.fit_intercept:
            x_mean = X.mean(axis=0)
            y_mean = y.mean()
            self.coef_ = np.linalg.lstsq(X - x_mean, y - y_mean, rcond=None)[0]
            self.intercept_ = float(y_mean - x_mean @ self.coef_)
        else:
            self.coef_ = np.linalg.lstsq(X, y, rcond=None)[0]
            self.intercept_ = 0.0

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict the target values for X.

        Args:
            X: Input samples, shape (n_samples, n_features).

        Returns:
            Predicted values, shape (n_samples,).

        Raises:
            NotFittedError: If the model has not been fitted.
            InvalidParameterError: If X is not numeric or contains NaN or infinite
                values.
            ShapeMismatchError: If X has an invalid shape or number of features.
        """
        X_arr = self._validate_X_predict(X)
        result: NDArray[np.float64] = X_arr @ self.coef_ + self.intercept_
        return result
