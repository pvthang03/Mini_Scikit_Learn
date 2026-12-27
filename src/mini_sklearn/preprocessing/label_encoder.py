"""Encoding and decoding of categorical target labels."""

from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.base import BaseEstimator
from mini_sklearn.exceptions import (
    InvalidParameterError,
    ShapeMismatchError,
)
from mini_sklearn.mixins import ReprMixin, TransformerMixin


class LabelEncoder(ReprMixin, TransformerMixin, BaseEstimator):
    """Encode target labels into integer values."""

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Fit the encoder to target labels.

        Args:
            X: One-dimensional array of target labels.
            y: Ignored.

        Returns:
            The fitted encoder.

        Raises:
            ShapeMismatchError: If X is empty or not one-dimensional.
        """

        X = np.asarray(X)
        if X.ndim != 1 or X.size == 0:
            raise ShapeMismatchError("Invalid input shape.")
        self._is_fitted = False
        self._fit(X, y)
        self._is_fitted = True
        return self

    def _fit(
        self, X: NDArray[Any], y: ArrayLike | None = None
    ) -> None:
        """Learn unique classes and their corresponding integer values.

        Args:
            X: Validated target labels.
            y: Ignored.
        """

        self._classes = np.unique(X)
        self._mapping = {
            label: i for i, label in enumerate(self._classes)
        }

    def transform(self, X: ArrayLike) -> NDArray[np.int_]:
        """Encode target labels using the learned mapping.

        Args:
            X: One-dimensional array of target labels.

        Returns:
            An array of encoded integer labels.

        Raises:
            NotFittedError: If the encoder has not been fitted.
            ShapeMismatchError: If X is not one-dimensional.
            InvalidParameterError: If X contains unknown labels.
        """

        self._check_is_fitted()
        X = np.asarray(X)
        if X.ndim != 1:
            raise ShapeMismatchError("Input must be one-dimensional.")
        if not np.all(np.isin(X, self._classes)):
            raise InvalidParameterError("Input contains unknown labels.")
        return np.array(
            [self._mapping[label] for label in X],
            dtype=int
        )

    def inverse_transform(self, X: ArrayLike) -> NDArray[Any]:
        """Convert encoded integer values back to original labels.

        Args:
            X: One-dimensional array of encoded integer labels.

        Returns:
            An array of original target labels.

        Raises:
            NotFittedError: If the encoder has not been fitted.
            ShapeMismatchError: If X is not one-dimensional.
            InvalidParameterError: If X contains non-integer or
                out-of-range encoded values.
        """

        self._check_is_fitted()
        X = np.asarray(X)
        if X.ndim != 1:
            raise ShapeMismatchError("Input must be one-dimensional.")
        if not np.issubdtype(X.dtype, np.integer):
            raise InvalidParameterError("Encoded labels must be integers.")
        if np.any(X < 0) or np.any(X >= len(self._classes)):
            raise InvalidParameterError("Invalid encoded labels.")
        labels: NDArray[Any] = self._classes[X]
        return labels

    @property
    def classes_(self) -> NDArray[Any]:
        """Return a defensive copy of the learned classes."""

        return self._classes.copy()