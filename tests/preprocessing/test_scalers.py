"""Unit tests for feature scalers."""

import numpy as np
import pytest

from mini_sklearn.exceptions import (
    InvalidParameterError,
    NotFittedError,
    ShapeMismatchError,
)
from mini_sklearn.preprocessing.minmax_scaler import MinMaxScaler
from mini_sklearn.preprocessing.standard_scaler import StandardScaler


def test_standard_scaler():
    """Test standardization of numerical features."""

    X = np.array([[1, 2], [3, 6]])
    scaler = StandardScaler()
    result = scaler.fit_transform(X)
    expected  = np.array([[-1, -1], [1, 1]])
    np.testing.assert_allclose(result, expected)


def test_minmax_scaler():
    """Test min-max scaling with the default feature range."""

    X = [[1, 2], [2, 3], [3, 6]]
    scaler = MinMaxScaler()
    result = scaler.fit_transform(X)
    expected = np.array([[0, 0], [0.5, 0.25], [1, 1]])
    np.testing.assert_allclose(result, expected)


def test_minmax_scaler_custom_range():
    """Test min-max scaling with a custom feature range."""

    X = [[1, 2], [2, 4], [3, 6]]
    scaler = MinMaxScaler(feature_range=(-1, 1))
    result = scaler.fit_transform(X)
    expected = np.array([[-1, -1], [0, 0], [1, 1]])
    np.testing.assert_allclose(result, expected)


def test_constant_feature():
    """Test scaling of constant features."""

    X = [[5], [5], [5]]
    for scaler in [StandardScaler(), MinMaxScaler()]:
        result = scaler.fit_transform(X)
        np.testing.assert_allclose(result, [[0], [0], [0]])


def test_transform_new_data():
    """Test transformation of new data using fitted scalers."""

    standard = StandardScaler().fit([[0], [4]])
    minmax = MinMaxScaler().fit([[0], [4]])
    np.testing.assert_allclose(standard.transform([[6]]), [[2]])
    np.testing.assert_allclose(minmax.transform([[6]]), [[1.5]])


def test_not_fitted():
    """Test transformation before fitting."""

    for scaler in [StandardScaler(), MinMaxScaler()]:
        with pytest.raises(NotFittedError):
            scaler.transform([[1, 2]])


def test_invalid_feature_range():
    """Test initialization with an invalid feature range."""

    with pytest.raises(InvalidParameterError):
        MinMaxScaler(feature_range=(5, 1))


def test_feature_mismatch():
    """Test transformation with an incorrect number of features."""

    for scaler in [StandardScaler(), MinMaxScaler()]:
        scaler.fit([[1, 2], [3, 4]])
        with pytest.raises(ShapeMismatchError):
            scaler.transform([[1, 2, 3]])
