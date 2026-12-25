import numpy as np
from mini_sklearn.base import BaseEstimator
from mini_sklearn.mixins import ReprMixin, TransformerMixin

class LabelEncoder(ReprMixin, TransformerMixin, BaseEstimator):
    """Encode target labels into integer values."""

    def fit(self, X, y=None):
        """Fit the encoder to target labels.

        Args:
            X: One-dimensional array of target labels.
            y: Ignored.

        Returns:
            The fitted encoder.

        Raises:
            ValueError: If the input shape is invalid.
        """

        X = np.asarray(X)
        if X.ndim != 1 or X.size == 0:
            raise ValueError("Invalid input shape.")
        self._is_fitted = False
        self._fit(X, y)
        self._is_fitted = True
        return self

    def _fit(self, X, y=None):
        """Learn unique classes and their corresponding integer values.

        Args:
            X: One-dimensional array of target labels.
            y: Ignored.

        Returns:
            None.
        """

        self._classes = np.unique(X)
        self._mapping = {
            label: i for i, label in enumerate(self._classes)
        }

    def transform(self, X):
        """Encode target labels using the learned mapping.

        Args:
            X: One-dimensional array of target labels.

        Returns:
            Encoded integer values.

        Raises:
            ValueError: If the encoder has not been fitted,
                the input shape is invalid or contains unknown labels.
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

    def inverse_transform(self, X):
        """Convert encoded integer values back to original labels.

        Args:
            X: One-dimensional array of encoded integer values.

        Returns:
            Original target labels.

        Raises:
            ValueError: If the encoder has not been fitted,
                the input shape is invalid or contains invalid values.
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
    def classes_(self):
        """Return a defensive copy of the learned classes."""

        return self._classes.copy()