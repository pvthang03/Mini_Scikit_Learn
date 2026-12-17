# [A] BaseEstimator (ABC: get_params/set_params, fit() kiểm tra đầu vào rồi gọi _fit() trừu tượng), BaseClassifier, BaseRegressor.
from abc import ABC



class BaseEstimator(ABC):
    def get_params(deep):
        pass

    def set_params(**params):
        pass

    def fit(X, y):
        pass

    def _fit(X, y):
        pass



class BaseRegressor(BaseEstimator):
    pass



class BaseClassifier(BaseEstimator):
    pass



class KMeans(BaseEstimator, ):
    pass