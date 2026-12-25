"""Structural types describing the estimator interface.

Code that depends on these protocols works with any object that provides the
required methods, without inheriting from a concrete class.
"""

from typing import Any, Protocol, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray


class Estimator(Protocol):
    """Object that learns from data and exposes its parameters.

    Methods
    -------
    fit(X, y=None)
        Learn from the training data and return the estimator itself.
    get_params(deep=True)
        Return the parameters as a dictionary.
    set_params(**params)
        Update the parameters and return the estimator itself.
    """

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self: ...
    def get_params(self, deep: bool = True) -> dict[str, Any]: ...
    def set_params(self, **params: Any) -> Self: ...


class Predictor(Estimator, Protocol):
    """Estimator that can make predictions.

    Methods
    -------
    predict(X)
        Return one prediction for each sample in X.
    """

    def predict(self, X: ArrayLike) -> NDArray[Any]: ...


class Transformer(Estimator, Protocol):
    """Estimator that can transform data.

    Methods
    -------
    transform(X)
        Return the transformed version of X.
    """

    def transform(self, X: ArrayLike) -> NDArray[np.float64]: ...
