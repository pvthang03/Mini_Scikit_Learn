from abc import ABC, abstractmethod


class BaseScaler(ABC):
    """Abstract base class for feature scalers."""

    @abstractmethod
    def _fit(self, X, y=None):
        """Learn scaling parameters from data.
        
        Args:
            X: Data with shape (number_samples, number_features).
            y: Ignored.
        
        Returns:
            None.
        """

    @abstractmethod
    def transform(self, X):
        """Scaling data using learned parameters.
        
        Args:
            X: Data with shape (number_samples, number_features).
        
        Returns:
            Scaled data.
        
        Raise:
            NotFittedError: If the scaler has not been fitted.
            ShapeMisMatchError: If the number of features is incorrect.
        """