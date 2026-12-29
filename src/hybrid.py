"""Stacking ensemble with leakage-safe SMOTE.

For every CV fold, SMOTE is applied to the fold's TRAIN part only; the base models
predict the untouched validation part. Those out-of-fold probabilities (true class
distribution) train the meta-learner, so it also corrects the probability inflation
caused by training base models on oversampled data.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


class HybridStack:
    def __init__(self, factories, resampler, n_splits=5, seed=42):
        self.factories, self.resampler = factories, resampler
        self.n_splits, self.seed = n_splits, seed

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        names = list(self.factories)
        oof = np.zeros((len(X), len(names)))
        skf = StratifiedKFold(self.n_splits, shuffle=True, random_state=self.seed)
        for tr, va in skf.split(X, y):
            Xr, yr = self.resampler(X[tr], y[tr], self.seed)
            for j, n in enumerate(names):
                oof[va, j] = self.factories[n]().fit(Xr, yr).predict_proba(X[va])[:, 1]
        self.meta = LogisticRegression(max_iter=1000).fit(oof, y)
        self.oof_proba_ = self.meta.predict_proba(oof)[:, 1]
        Xr, yr = self.resampler(X, y, self.seed)
        self.base_models = {n: self.factories[n]().fit(Xr, yr) for n in names}
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        P = np.column_stack([m.predict_proba(X)[:, 1] for m in self.base_models.values()])
        return self.meta.predict_proba(P)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
