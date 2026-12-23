"""Mixins that add shared behavior to estimators.

List the mixins first and the base class last when inheriting, for example
``class KNN(ReprMixin, ClassifierMixin, BaseClassifier)``.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.exceptions import ShapeMismatchError
from mini_sklearn.protocols import Estimator, Predictor, Transformer


class ReprMixin:
    """Mixin that adds a readable string representation.

    The result looks like ``KNN(n_neighbors=3, metric='euclidean')``.
    """

    def __repr__(self: Estimator) -> str:
        """Return the class name followed by its current parameters.

        Returns
        -------
        str
            String representation of the estimator.
        """
        parts = []
        for name, value in self.get_params(deep=False).items():
            parts.append(f"{name}={value!r}")
        return f"{type(self).__name__}({', '.join(parts)})"


class ClassifierMixin:
    """Mixin that adds an accuracy score to classifiers."""

    def score(self: Predictor, X: ArrayLike, y: ArrayLike) -> float:
        """Return the accuracy of the predictions for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels for X.

        Returns
        -------
        float
            Fraction of correctly classified samples, between 0 and 1.

        Raises
        ------
        ShapeMismatchError
            If y and the predictions have different shapes.
        """
        y_pred = self.predict(X)
        y_true = np.asarray(y)
        if y_true.shape != y_pred.shape:
            raise ShapeMismatchError("y and the predictions must have the same shape")
        return float(np.mean(y_pred == y_true))


class TransformerMixin:
    """Mixin that adds ``fit_transform`` to transformers."""

    def fit_transform(
        self: Transformer, X: ArrayLike, y: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """Fit the transformer to X and return the transformed X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.
        y : array-like of shape (n_samples,) or None, default=None
            Target values, passed to ``fit``.

        Returns
        -------
        ndarray
            The transformed samples.
        """
        return self.fit(X, y).transform(X)
