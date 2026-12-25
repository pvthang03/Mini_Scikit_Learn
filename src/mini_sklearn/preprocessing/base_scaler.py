from abc import abstractmethod
from mini_sklearn.base import BaseEstimator
from mini_sklearn.mixins import ReprMixin, TransformerMixin

class BaseScaler(ReprMixin, TransformerMixin, BaseEstimator):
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