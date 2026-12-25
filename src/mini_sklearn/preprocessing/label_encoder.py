import numpy as np


class LabelEncoder:
    """Encode target labels into integer values."""

    def _fit(self, x, y=None):
        """Learn unique classes and their corresponding integer values.

        Args:
            X: One-dimensional array of target labels.
            y: Ignored.

        Returns:
            None.

        Raises:
            ValueError: If the input is not one-dimensional or is empty.
        """
        if x.ndim != 1 or x.size == 0:
            raise ValueError