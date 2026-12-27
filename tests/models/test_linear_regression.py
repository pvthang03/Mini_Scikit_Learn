import pytest

from mini_sklearn.models.linear_regression import LinearRegression


@pytest.fixture
def model():
    X = [[1], [2], [3]]
    y = [3, 5, 7]
    return LinearRegression().fit(X, y)


def test_coef(model):
    assert model.coef_[0] == pytest.approx(2)


def test_intercept(model):
    assert model.intercept_ == pytest.approx(1)


def test_predict(model):
    assert model.predict([[10]])[0] == pytest.approx(21)
