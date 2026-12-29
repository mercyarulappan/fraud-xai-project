"""Base learners. XGBoost is used if installed, else sklearn's HistGradientBoosting."""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

SEED = 42
CONFIG = {"rf_trees": 150, "gb_iter": 200}

try:
    from xgboost import XGBClassifier
    GB_NAME, HAS_XGB = "XGBoost", True
except Exception:  # pragma: no cover
    XGBClassifier, GB_NAME, HAS_XGB = None, "GradientBoosting (HGB fallback)", False


def make_lr():
    return LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)


def make_rf(class_weight=None):
    return RandomForestClassifier(n_estimators=CONFIG["rf_trees"], min_samples_leaf=2,
                                  n_jobs=-1, random_state=SEED, class_weight=class_weight)


def make_gb():
    if HAS_XGB:
        return XGBClassifier(n_estimators=CONFIG["gb_iter"], max_depth=5, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                             n_jobs=-1, random_state=SEED)
    return HistGradientBoostingClassifier(max_iter=CONFIG["gb_iter"], max_depth=5,
                                          learning_rate=0.1, random_state=SEED)


BASE_FACTORIES = {"Logistic Regression": make_lr, "Random Forest": make_rf, GB_NAME: make_gb}
