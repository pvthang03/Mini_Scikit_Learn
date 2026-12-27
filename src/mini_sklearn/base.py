"""Base classes shared by every estimator in mini_sklearn."""

from abc import ABC, abstractmethod
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.exceptions import (
    InvalidParameterError,
    NotFittedError,
    ShapeMismatchError,
)


class BaseEstimator(ABC):
    """Abstract base class for all estimators.

    It provides parameter management, input validation and the training
    workflow. Training follows the Template Method pattern: the public ``fit``
    method validates the data and then calls the abstract ``_fit`` hook, which
    each subclass implements.

    Attributes:
        n_features_in_: Number of features seen during ``fit``. Only available after
            fitting.

    Note:
        Subclasses must list every ``__init__`` parameter in ``_param_names`` and
        store each one in an attribute of the same name. A missing name is silently
        ignored by ``get_params``.
    """

    _param_names: tuple[str, ...] = ()  # __init__ parameter names, set by subclasses
    n_features_in_: int  # only available after fitting

    def __init__(self) -> None:
        """Initialize the estimator in the unfitted state."""
        self._is_fitted = False

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the parameters of this estimator.

        Args:
            deep: If True, also return the parameters of nested estimators, using keys
                of the form ``<name>__<nested_name>``. Defaults to True.

        Returns:
            Parameter names mapped to their current values.
        """
        params: dict[str, Any] = {}
        for name in self._param_names:
            value = getattr(self, name)
            params[name] = value
            if deep and isinstance(value, BaseEstimator):
                for sub_name, sub_value in value.get_params(deep=True).items():
                    params[f"{name}__{sub_name}"] = sub_value
        return params

    def set_params(self, **params: Any) -> Self:
        """Set the parameters of this estimator.

        All names are checked before any value is assigned, so an unknown name
        leaves every parameter unchanged.

        Args:
            **params: Parameter names and their new values.

        Returns:
            The estimator itself.

        Raises:
            InvalidParameterError: If a name is not a parameter of this estimator.
        """
        for key in params:
            if key not in self._param_names:
                raise InvalidParameterError(f"Unknown parameter: {key}")
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def _validate_X(self, X: ArrayLike) -> NDArray[np.float64]:
        """Convert X to a two-dimensional float array and validate it.

        Args:
            X: Input samples, shape (n_samples, n_features).

        Returns:
            The validated samples, shape (n_samples, n_features).

        Raises:
            InvalidParameterError: If X is not numeric or contains NaN or infinite
                values.
            ShapeMismatchError: If X is not two-dimensional or has no samples.
        """
        try:
            arr = np.asarray(X, dtype=np.float64)
        except (TypeError, ValueError) as err:
            raise InvalidParameterError("X must be numeric") from err
        if arr.ndim != 2:
            raise ShapeMismatchError("X must be a 2-dimensional array")
        if arr.shape[0] == 0:
            raise ShapeMismatchError("X must contain at least one sample")
        if not np.isfinite(arr).all():
            raise InvalidParameterError("X must not contain NaN or infinite values")
        return arr

    def _validate_y(
        self, X: NDArray[np.float64], y: ArrayLike | None
    ) -> NDArray[Any] | None:
        """Convert y to a one-dimensional array and validate it.

        This is a hook with a default behavior: ``y=None`` is accepted so that
        unsupervised estimators work. Subclasses may override it.

        Args:
            X: Validated input samples, shape (n_samples, n_features).
            y: Target values, shape (n_samples,), or None.

        Returns:
            The validated targets, shape (n_samples,), or None if ``y`` is None.

        Raises:
            ShapeMismatchError: If y is not one-dimensional or its length differs from
                the number of samples in X.
        """
        if y is None:
            return None
        arr = np.asarray(y)
        if arr.ndim != 1:
            raise ShapeMismatchError("y must be a 1-dimensional array")
        if arr.shape[0] != X.shape[0]:
            raise ShapeMismatchError("X and y must have the same number of samples")
        return arr

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Fit the estimator to the training data.

        This is a template method: subclasses must implement ``_fit`` and should
        not override ``fit``.

        Args:
            X: Training samples, shape (n_samples, n_features).
            y: Target values, shape (n_samples,), or None. Ignored by unsupervised
                estimators.

        Returns:
            The fitted estimator.

        Raises:
            InvalidParameterError: If the data or a parameter has an invalid value.
            ShapeMismatchError: If X or y has an invalid shape.
        """
        X_arr = self._validate_X(X)
        y_arr = self._validate_y(X_arr, y)
        self._is_fitted = False
        self.n_features_in_ = X_arr.shape[1]
        self._fit(X_arr, y_arr)
        self._is_fitted = True
        return self

    @abstractmethod
    def _fit(self, X: NDArray[np.float64], y: NDArray[Any] | None) -> None:
        """Run the training algorithm on validated data.

        Subclasses must implement this method and store everything they learn in
        attributes whose names end with an underscore.

        Args:
            X: Validated training samples, shape (n_samples, n_features).
            y: Validated target values, shape (n_samples,), or None.
        """

    @property
    def is_fitted(self) -> bool:
        """Whether the estimator has been fitted (read-only)."""
        return self._is_fitted

    def _check_is_fitted(self) -> None:
        """Ensure that the estimator has been fitted.

        Raises:
            NotFittedError: If ``fit`` has not completed successfully.
        """
        if not self._is_fitted:
            raise NotFittedError(f"{type(self).__name__} is not fitted yet")

    def _validate_X_predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Validate X before prediction or transformation.

        Every ``predict`` and ``transform`` method should call this first.

        Args:
            X: Input samples, shape (n_samples, n_features).

        Returns:
            The validated samples, shape (n_samples, n_features).

        Raises:
            NotFittedError: If the estimator has not been fitted.
            InvalidParameterError: If X is not numeric or contains NaN or infinite
                values.
            ShapeMismatchError: If X has an invalid shape or a different number of
                features than the training data.
        """
        self._check_is_fitted()
        arr = self._validate_X(X)
        if arr.shape[1] != self.n_features_in_:
            raise ShapeMismatchError(
                "X must have the same number of features as the training data"
            )
        return arr


class BaseRegressor(BaseEstimator):
    """Abstract base class for regressors.

    Targets are required during ``fit`` and are converted to floating point.
    """

    def __init__(self) -> None:
        """Initialize the regressor in the unfitted state."""
        super().__init__()

    def _validate_y(
        self, X: NDArray[np.float64], y: ArrayLike | None
    ) -> NDArray[Any] | None:
        """Validate y, which is required for regression.

        Args:
            X: Validated input samples, shape (n_samples, n_features).
            y: Target values, shape (n_samples,), or None.

        Returns:
            The validated targets as floating-point numbers, shape (n_samples,).

        Raises:
            ShapeMismatchError: If y is None, is not one-dimensional or does not match
                X.
            InvalidParameterError: If y is not numeric or contains NaN or infinite
                values.
        """
        if y is None:
            raise ShapeMismatchError("y is required for fitting")
        arr = super()._validate_y(X, y)
        try:
            y_arr = np.asarray(arr, dtype=np.float64)
        except (TypeError, ValueError) as err:
            raise InvalidParameterError("y must be numeric") from err
        if not np.isfinite(y_arr).all():
            raise InvalidParameterError("y must not contain NaN or infinite values")
        return y_arr


class BaseClassifier(BaseEstimator):
    """Abstract base class for classifiers.

    Labels are required during ``fit`` and keep their original data type.
    """

    def __init__(self) -> None:
        """Initialize the classifier in the unfitted state."""
        super().__init__()

    def _validate_y(
        self, X: NDArray[np.float64], y: ArrayLike | None
    ) -> NDArray[Any] | None:
        """Validate y, which is required for classification.

        Args:
            X: Validated input samples, shape (n_samples, n_features).
            y: Target values, shape (n_samples,), or None.

        Returns:
            The validated labels in their original data type, shape (n_samples,).

        Raises:
            ShapeMismatchError: If y is None, is not one-dimensional or does not match
                X.
            InvalidParameterError: If y contains NaN or infinite values.
        """
        if y is None:
            raise ShapeMismatchError("y is required for fitting")
        arr = np.asarray(super()._validate_y(X, y))
        if arr.dtype.kind == "f" and not np.isfinite(arr).all():
            raise InvalidParameterError("y must not contain NaN or infinite values")
        return arr
