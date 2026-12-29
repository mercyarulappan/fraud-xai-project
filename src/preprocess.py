"""Cleaning, feature engineering, one-hot encoding and scaling in one reusable object.

Fit on TRAIN only; the same object is reused at inference time by the dashboard.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class Preprocessor:
    def fit(self, df: pd.DataFrame):
        df = self._clean(df)
        eng = self._engineer(df)
        self.cat_cols = list(eng.select_dtypes(exclude="number").columns)
        self.num_medians = eng.select_dtypes(include="number").median().to_dict()
        X = pd.get_dummies(eng, columns=self.cat_cols, dtype=float)
        self.columns = list(X.columns)
        self.scaler = StandardScaler().fit(X.fillna(self.num_medians))
        return self

    @staticmethod
    def _clean(df):
        return df.drop_duplicates().reset_index(drop=True) if len(df) > 1 else df.copy()

    @staticmethod
    def _engineer(df):
        d = df.copy()
        if {"amount", "avg_spend_30d"} <= set(d.columns):
            d["amount_ratio"] = d["amount"] / (d["avg_spend_30d"] + 1)      # spend deviation
            d["log_amount"] = np.log1p(d["amount"])
        if "hour" in d.columns:
            d["is_night"] = (d["hour"] <= 5).astype(int)
        if {"amount", "txn_count_24h"} <= set(d.columns):
            d["spend_velocity"] = d["amount"] * d["txn_count_24h"]           # frequency x value
        return d

    def engineered(self, df):
        """Encoded but UNSCALED features (human-readable values for explanations)."""
        X = pd.get_dummies(self._engineer(df), columns=self.cat_cols, dtype=float)
        X = X.reindex(columns=self.columns, fill_value=0.0)
        return X.fillna(self.num_medians)

    def transform(self, df):
        X = self.engineered(df)
        return pd.DataFrame(self.scaler.transform(X), columns=self.columns, index=X.index)
