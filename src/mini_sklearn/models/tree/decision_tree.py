"""Decision tree classifier."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mini_sklearn.base import BaseClassifier
from mini_sklearn.exceptions import InvalidParameterError
from mini_sklearn.mixins import ClassifierMixin, ReprMixin
from mini_sklearn.models.tree.criteria import entropy, gini
from mini_sklearn.models.tree.node import Node


class DecisionTreeClassifier(ReprMixin, ClassifierMixin, BaseClassifier):
    """Decision tree classifier using binary recursive splitting."""

    _param_names = ("criterion", "max_depth")

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: int | None = None,
    ) -> None:
        """Initialize the decision tree classifier.

        Args:
            criterion: Impurity criterion, either "gini" or "entropy".
            max_depth: Maximum tree depth. If None, the depth is unlimited.

        Raises:
            InvalidParameterError: If criterion or max_depth is invalid.
        """
        super().__init__()
        if criterion not in ("gini", "entropy"):
            raise InvalidParameterError(
                "criterion must be 'gini' or 'entropy'."
            )

        if max_depth is not None and (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or max_depth < 1
        ):
            raise InvalidParameterError(
                "max_depth must be a positive integer or None."
            )

        self.criterion = criterion
        self.max_depth = max_depth

    def _information_gain(
        self,
        y: NDArray[Any],
        y_left: NDArray[Any],
        y_right: NDArray[Any],
    ) -> float:
        """Calculate the weighted impurity decrease after a split.

        Args:
            y: Class labels of the parent node.
            y_left: Class labels of the left child node.
            y_right: Class labels of the right child node.

        Returns:
            Impurity decrease computed using the selected criterion.
        """
        impurity_fn = gini
        if self.criterion == 'entropy':
            impurity_fn = entropy
        i = impurity_fn(y)
        i_l = impurity_fn(y_left)
        i_r = impurity_fn(y_right)
        p_l = len(y_left) / len(y)
        p_r = len(y_right) / len(y)
        return i - i_l * p_l - i_r * p_r