import pytest

from mini_sklearn.exceptions import (
    InvalidParameterError,
    MiniSklearnError,
    NotFittedError,
    ShapeMismatchError,
)


@pytest.mark.parametrize(
    "exc_cls",
    [InvalidParameterError, NotFittedError, ShapeMismatchError],
)
def test_exception_inheritance(exc_cls: type[MiniSklearnError]) -> None:
    assert issubclass(exc_cls, MiniSklearnError)
    assert issubclass(exc_cls, Exception)


@pytest.mark.parametrize(
    "exc_cls, message",
    [
        (MiniSklearnError, "base error"),
        (InvalidParameterError, "invalid value"),
        (NotFittedError, "not fitted"),
        (ShapeMismatchError, "wrong shape"),
    ],
)
def test_raise_and_catch_by_base(
    exc_cls: type[MiniSklearnError], message: str
) -> None:
    with pytest.raises(MiniSklearnError, match=message):
        raise exc_cls(message)
