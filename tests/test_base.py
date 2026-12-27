"""Tests for the base estimator."""

import pytest

from mini_sklearn.exceptions import (
    InvalidParameterError,
    NotFittedError,
    ShapeMismatchError,
)
from mini_sklearn.models.linear_regression import LinearRegression


def test_get_params() -> None:
    model = LinearRegression(fit_intercept=False)

    params = model.get_params()

    assert params == {"fit_intercept": False}


def test_predict_before_fit_raises() -> None:
    model = LinearRegression()

    with pytest.raises(NotFittedError):
        model.predict([[1.0], [2.0]])


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_fit_rejects_bad_value(bad_value: float) -> None:
    with pytest.raises(InvalidParameterError):
        LinearRegression().fit([[1.0], [bad_value]], [1.0, 2.0])


def test_set_params_unknown_name_raises() -> None:
    model = LinearRegression()

    with pytest.raises(InvalidParameterError):
        model.set_params(abc=1)


def test_fit_rejects_1d_X() -> None:
    with pytest.raises(ShapeMismatchError):
        LinearRegression().fit([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])


def test_fit_rejects_different_lengths() -> None:
    with pytest.raises(ShapeMismatchError):
        LinearRegression().fit([[1.0], [2.0], [3.0]], [1.0, 2.0])
