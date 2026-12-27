"""Node structure for decision trees."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Node:
    """Represent a node in a decision tree.

    Attributes:
        feature: Index of the feature used for splitting.
        threshold: Threshold used for splitting.
        left: Left child node.
        right: Right child node.
        value: Predicted class label of a leaf node.
    """

    feature: int | None = None
    threshold: float | None = None
    left: Node | None = None
    right: Node | None = None
    value: Any = None

    def is_leaf(self) -> bool:
        """Return whether the node is a leaf."""

        return self.left is None and self.right is None