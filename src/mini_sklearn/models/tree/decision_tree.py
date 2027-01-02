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
        if self.criterion == "entropy":
            impurity_fn = entropy
        i = impurity_fn(y)
        i_left = impurity_fn(y_left)
        i_right = impurity_fn(y_right)
        p_left = len(y_left) / len(y)
        p_right = len(y_right) / len(y)
        return i - i_left * p_left - i_right * p_right

    def _best_split(
        self,
        X: NDArray[np.float64],
        y: NDArray[Any],
    ) -> tuple[int, float] | None:
        """Find the best feature and threshold to split a node.

        Args:
            X: Feature matrix of the current node.
            y: Class labels of the current node.

        Returns:
            A tuple containing the best feature index and threshold,
            or None if no valid split exists.
        """
        best_gain = -np.inf
        best_split = None
        for feature in range(X.shape[1]):
            values = np.unique(X[:, feature])
            for i in range(len(values) - 1):
                threshold = float(values[i] / 2 + values[i + 1] / 2)
                if threshold >= values[i + 1]:
                    threshold = float(values[i])
                mask = X[:, feature] <= threshold
                y_left = y[mask]
                y_right = y[~mask]
                gain = self._information_gain(y, y_left, y_right)
                if gain > best_gain:
                    best_gain = gain
                    best_split = (feature, threshold)
        return best_split

    def _build_tree(
        self,
        X: NDArray[np.float64],
        y: NDArray[Any],
        depth: int,
    ) -> Node:
        """Recursively build a decision tree.

        Args:
            X: Feature matrix of the current node.
            y: Class labels of the current node.
            depth: Current depth of the tree.

        Returns:
            Root node of the constructed subtree.
        """
        labels, counts = np.unique(y, return_counts=True)
        majority = labels[np.argmax(counts)]
        if len(labels) == 1:
            return Node(value=majority)
        if self.max_depth is not None and depth >= self.max_depth:
            return Node(value=majority)
        split = self._best_split(X, y)
        if split is None:
            return Node(value=majority)
        feature, threshold = split
        mask = X[:, feature] <= threshold
        left = self._build_tree(X[mask], y[mask], depth + 1)
        right = self._build_tree(X[~mask], y[~mask], depth + 1)
        return Node(
            feature=feature,
            threshold=threshold,
            left=left,
            right=right,
        )

    def _fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[Any] | None,
    ) -> None:
        """Build the decision tree from training data.

        Args:
            X: Validated training samples.
            y: Validated class labels.
        """
        self.classes_ = np.unique(y)
        self.root_ = self._build_tree(X, y, 0)

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        """Predict the class labels of input samples.

        Args:
            X: Input samples of shape (n_samples, n_features).

        Returns:
            Predicted class labels of shape (n_samples,).

        Raises:
            NotFittedError: If the classifier has not been fitted.
            ShapeMismatchError: If X has an invalid shape or feature count.
            InvalidParameterError: If X contains invalid values.
        """
        X_arr = self._validate_X_predict(X)
        preds = []
        for x in X_arr:
            node = self.root_
            while not node.is_leaf():
                if x[node.feature] <= node.threshold:
                    node = node.left
                else:
                    node = node.right
            preds.append(node.value)
        return np.array(preds, dtype=self.classes_.dtype)