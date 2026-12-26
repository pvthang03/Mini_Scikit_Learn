"""Encoding and decoding of categorical target labels."""

from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.base import BaseEstimator
from mini_sklearn.mixins import ReprMixin, TransformerMixin


class LabelEncoder(ReprMixin, TransformerMixin, BaseEstimator):
    """Encode target labels into integer values."""

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Fit the encoder to target labels.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            Target labels.
        y : array-like or None, default=None
            Ignored.

        Returns
        -------
        self : LabelEncoder
            Fitted encoder.

        Raises
        ------
        ValueError
            If X is not one-dimensional or is empty.
        """

        X = np.asarray(X)
        if X.ndim != 1 or X.size == 0:
            raise ValueError("Invalid input shape.")
        self._is_fitted = False
        self._fit(X, y)
        self._is_fitted = True
        return self

    def _fit(
        self, X: NDArray[Any], y: ArrayLike | None = None
    ) -> None:
        """Learn unique classes and their corresponding integer values.

        Parameters
        ----------
        X : ndarray of shape (n_samples,)
            Validated target labels.
        y : array-like or None, default=None
            Ignored.
        """

        self._classes = np.unique(X)
        self._mapping = {
            label: i for i, label in enumerate(self._classes)
        }

    def transform(self, X: ArrayLike) -> NDArray[np.int_]:
        """Encode target labels using the learned mapping.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            Target labels to encode.

        Returns
        -------
        ndarray of shape (n_samples,)
            Encoded integer labels.

        Raises
        ------
        ValueError
            If the encoder has not been fitted, X is not
            one-dimensional, or X contains unknown labels.
        """

        if not self._is_fitted:
            raise ValueError("Encoder has not been fitted.")
        X = np.asarray(X)
        if X.ndim != 1:
            raise ValueError("Input must be one-dimensional.")
        if not np.all(np.isin(X, self._classes)):
            raise ValueError("Input contains unknown labels.")
        return np.array(
            [self._mapping[label] for label in X],
            dtype=int
        )

    def inverse_transform(self, X: ArrayLike) -> NDArray[Any]:
        """Convert encoded integer values back to original labels.

        Parameters
        ----------
        X : array-like of shape (n_samples,)
            Encoded integer labels.

        Returns
        -------
        ndarray of shape (n_samples,)
            Original target labels.

        Raises
        ------
        ValueError
            If the encoder has not been fitted, X is not
            one-dimensional, or X contains invalid encoded values.
        """

        if not self._is_fitted:
            raise ValueError("Encoder has not been fitted.")
        X = np.asarray(X)
        if X.ndim != 1:
            raise ValueError("Input must be one-dimensional.")
        if not np.issubdtype(X.dtype, np.integer):
            raise ValueError("Encoded labels must be integers.")
        if np.any(X < 0) or np.any(X >= len(self._classes)):
            raise ValueError("Invalid encoded labels.")
        return self._classes[X]

    @property
    def classes_(self) -> NDArray[Any]:
        """Return a defensive copy of the learned classes."""

        return self._classes.copy()