from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
import numpy as np


class SentinelCapper(BaseEstimator, TransformerMixin):
    def __init__(self, sentinel=96):
        self.sentinel = sentinel

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        numeric_cols = X.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            X[col] = X[col].replace(self.sentinel, np.nan)

        return X