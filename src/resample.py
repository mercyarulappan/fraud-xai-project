"""SMOTE wrapper: imbalanced-learn if installed, otherwise a faithful minimal SMOTE."""
import numpy as np
from sklearn.neighbors import NearestNeighbors

try:
    from imblearn.over_sampling import SMOTE
    BACKEND = "imbalanced-learn SMOTE"
except Exception:  # pragma: no cover
    SMOTE = None
    BACKEND = "built-in SMOTE (imbalanced-learn not installed)"

RATIO = 0.5   # minority becomes 50% of majority (full 1:1 adds more synthetic noise)


def _simple_smote(X, y, ratio, seed, k=5):
    rng = np.random.default_rng(seed)
    Xmin = X[y == 1]
    n_new = int(ratio * (y == 0).sum()) - len(Xmin)
    if n_new <= 0 or len(Xmin) < 2:
        return X, y
    k = min(k, len(Xmin) - 1)
    idx = NearestNeighbors(n_neighbors=k + 1).fit(Xmin).kneighbors(Xmin)[1]
    base = rng.integers(0, len(Xmin), n_new)
    neigh = idx[base, rng.integers(1, k + 1, n_new)]
    new = Xmin[base] + rng.random((n_new, 1)) * (Xmin[neigh] - Xmin[base])
    return np.vstack([X, new]), np.concatenate([y, np.ones(n_new, dtype=y.dtype)])


def smote_resample(X, y, seed=42):
    X, y = np.asarray(X), np.asarray(y)
    if SMOTE is not None:
        return SMOTE(sampling_strategy=RATIO, k_neighbors=5, random_state=seed).fit_resample(X, y)
    return _simple_smote(X, y, RATIO, seed)


def no_resample(X, y, seed=42):
    return np.asarray(X), np.asarray(y)
