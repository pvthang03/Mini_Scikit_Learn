"""Exception hierarchy for mini_sklearn."""


class MiniSklearnError(Exception):
    """Base class for all exceptions."""


class InvalidParameterError(MiniSklearnError):
    """Raised when an input parameter is invalid."""


class NotFittedError(MiniSklearnError):
    """Raised when predict or transform is called before fit."""


class ShapeMismatchError(MiniSklearnError):
    """Raised when input arrays have mismatched shapes."""
