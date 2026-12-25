import numpy as np
from mini_sklearn.preprocessing.standard_scaler import StandardScaler
from mini_sklearn.preprocessing.minmax_scaler import MinMaxScaler


def test_standard_scaler():
    X = np.array([[1, 2], [3, 6]])
    scaler = StandardScaler()
    result = scaler.fit_transform(X)
    expected  = np.array([[-1, -1], [1, 1]])
    np.testing.assert_allclose(result, expected)

def test_minmax_scaler():
    X = [[1, 2], [2, 3], [3, 6]]
    scaler = MinMaxScaler()
    result = scaler.fit_transform(X)
    expected = np.array([[0, 0], [0.5, 0.25], [1, 1]])
    np.testing.assert_allclose(result, expected)

def test_minmax_scaler_custom_range():
    X = [[1, 2], [2, 4], [3, 6]]
    scaler = MinMaxScaler(feature_range=(-1, 1))
    result = scaler.fit_transform(X)
    expected = np.array([[-1, -1], [0, 0], [1, 1]])
    np.testing.assert_allclose(result, expected)

def test_constant_feature():
    X = [[5], [5], [5]]
    for scaler in [StandardScaler(), MinMaxScaler()]:
        result = scaler.fit_transform(X)
        np.testing.assert_allclose(result, [[0], [0], [0]])

def test_transform_new_data():
    standard = StandardScaler().fit([[0], [4]])
    minmax = MinMaxScaler().fit([[0], [4]])
    np.testing.assert_allclose(standard.transform([[6]]), [[2]])
    np.testing.assert_allclose(minmax.transform([[6]]), [[1.5]])