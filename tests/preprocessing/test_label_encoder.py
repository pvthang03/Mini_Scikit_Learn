"""Unit tests for label encoding."""

import numpy as np
import pytest

from mini_sklearn.exceptions import InvalidParameterError, NotFittedError
from mini_sklearn.preprocessing.label_encoder import LabelEncoder


def test_label_encoder():
    """Test encoding of categorical labels."""

    X = ["dog", "cat", "bird", "cat"]
    encoder = LabelEncoder()
    result = encoder.fit_transform(X)
    expected = np.array([2, 1, 0, 1])
    np.testing.assert_array_equal(result, expected)


def test_inverse_transform():
    """Test conversion of encoded values back to original labels."""

    X = ["dog", "cat", "bird", "cat"]
    encoder = LabelEncoder().fit(X)
    result = encoder.inverse_transform([2, 1, 0, 1])
    np.testing.assert_array_equal(result, X)


def test_classes():
    """Test whether learned classes are unique and sorted."""

    X = ["dog", "cat", "bird", "cat"]
    encoder = LabelEncoder().fit(X)
    expected = np.array(["bird", "cat", "dog"])
    np.testing.assert_array_equal(encoder.classes_, expected)


def test_single_class():
    """Test encoding when all labels are identical."""

    X = ["cat", "cat", "cat"]
    encoder = LabelEncoder()
    result = encoder.fit_transform(X)
    np.testing.assert_array_equal(result, [0, 0, 0])


def test_unknown_label():
    """Test transformation of an unknown label."""

    encoder = LabelEncoder().fit(["cat", "dog"])
    with pytest.raises(InvalidParameterError):
        encoder.transform(["bird"])


def test_invalid_encoded_value():
    """Test inverse transformation of an invalid encoded value."""

    encoder = LabelEncoder().fit(["cat", "dog"])
    with pytest.raises(InvalidParameterError):
        encoder.inverse_transform([2])


def test_not_fitted():
    """Test transformation before fitting."""

    encoder = LabelEncoder()
    with pytest.raises(NotFittedError):
        encoder.transform(["cat"])
