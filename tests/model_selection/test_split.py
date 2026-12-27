import numpy as np
import pytest

from mini_sklearn.exceptions import InvalidParameterError, ShapeMismatchError
from mini_sklearn.model_selection.split import train_test_split


@pytest.mark.parametrize("test_size, expected_test", [(0.2, 2), (0.25, 3), (0.5, 5)])
def test_train_test_split_sizes_and_pairing(
    test_size: float, expected_test: int
) -> None:
    X = np.column_stack([np.arange(10), np.arange(10)]).astype(np.float64)
    y = np.arange(10)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    assert X_test.shape == (expected_test, 2)
    assert X_train.shape == (10 - expected_test, 2)
    assert len(y_test) == expected_test
    assert len(y_train) == 10 - expected_test

    np.testing.assert_array_equal(X_train[:, 0], y_train)
    np.testing.assert_array_equal(X_test[:, 0], y_test)
    assert sorted(y_train.tolist() + y_test.tolist()) == list(range(10))


def test_train_test_split_reproducible_and_no_shuffle() -> None:
    X = np.arange(20, dtype=np.float64).reshape(10, 2)
    y = np.arange(10)

    split1 = train_test_split(X, y, test_size=0.3, random_state=7)
    split2 = train_test_split(X, y, test_size=0.3, random_state=7)

    for arr1, arr2 in zip(split1, split2, strict=True):
        np.testing.assert_array_equal(arr1, arr2)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, shuffle=False)

    np.testing.assert_array_equal(X_te, X[:3])
    np.testing.assert_array_equal(X_tr, X[3:])
    np.testing.assert_array_equal(y_te, y[:3])
    np.testing.assert_array_equal(y_tr, y[3:])


@pytest.mark.parametrize("bad_size", [0.0, 1.0, -0.2, 1.5, True])
def test_train_test_split_invalid_test_size(bad_size: float) -> None:
    X = np.zeros((10, 2), dtype=np.float64)
    y = np.zeros(10)

    with pytest.raises(InvalidParameterError):
        train_test_split(X, y, test_size=bad_size)


def test_train_test_split_shape_and_type_errors() -> None:
    with pytest.raises(ShapeMismatchError):
        train_test_split([1.0, 2.0, 3.0], [0, 1, 0])

    with pytest.raises(ShapeMismatchError):
        train_test_split([[1.0, 2.0]], [0])

    with pytest.raises(ShapeMismatchError):
        train_test_split(np.zeros((5, 2)), [0, 1, 2])

    with pytest.raises(InvalidParameterError):
        train_test_split([["a", "b"], ["c", "d"]], [0, 1])
