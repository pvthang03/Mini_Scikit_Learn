"""Shared data fixtures with fixed seeds for the test suite."""

import numpy as np
import pytest
from numpy.typing import NDArray

from mini_sklearn.datasets import Dataset, load_iris, load_regression_sample


@pytest.fixture
def seed() -> int:
    return 42


@pytest.fixture
def simple_classification_data() -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    rng = np.random.default_rng(42)

    group_a = rng.normal(loc=[0.0, 0.0], scale=0.5, size=(15, 2))
    group_b = rng.normal(loc=[4.0, 4.0], scale=0.5, size=(15, 2))

    X = np.vstack([group_a, group_b]).astype(np.float64)
    y = np.array([0] * 15 + [1] * 15, dtype=np.int64)

    return X, y


@pytest.fixture
def simple_regression_data() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rng = np.random.default_rng(42)

    X = rng.uniform(-2.0, 2.0, size=(30, 2)).astype(np.float64)
    y = (2.0 * X[:, 0] - X[:, 1] + 3.0).astype(np.float64)

    return X, y


@pytest.fixture
def iris_dataset() -> Dataset:
    return load_iris()


@pytest.fixture
def regression_dataset() -> Dataset:
    return load_regression_sample()
