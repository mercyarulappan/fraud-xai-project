"""Explainability layer: SHAP (tree model, fast) + LIME (on the full hybrid) + a
dependency-free occlusion fallback so the dashboard still works if shap/lime are missing.

Every method returns contributions to the FRAUD class; positive = pushes towards fraud.
"""
import time
import numpy as np

try:
    import shap
except Exception:  # pragma: no cover
    shap = None
try:
    from lime.lime_tabular import LimeTabularExplainer
except Exception:  # pragma: no cover
    LimeTabularExplainer = None


def _sv_fraud(raw):
    """Normalise SHAP output (list / 2-D / 3-D depending on model & version) to (n, f)."""
    arr = np.asarray(raw[1] if isinstance(raw, list) else raw)
    return arr[:, :, 1] if arr.ndim == 3 else arr


class Explainer:
    def __init__(self, bundle):
        self.hybrid = bundle["hybrid"]
        self.names = bundle["feature_names"]
        self.background = np.asarray(bundle["background"])
        self.tree_name = bundle["shap_model"]
        self.tree_model = self.hybrid.base_models[self.tree_name]
        self.shap_explainer = None
        if shap is not None:
            try:
                self.shap_explainer = shap.TreeExplainer(self.tree_model)
            except Exception:
                self.shap_explainer = None
        self.lime_explainer = None
        if LimeTabularExplainer is not None:
            self.lime_explainer = LimeTabularExplainer(
                self.background, feature_names=self.names, class_names=["legit", "fraud"],
                mode="classification", discretize_continuous=True, random_state=42)

    @property
    def available(self):
        m = ["occlusion"]
        if self.shap_explainer is not None:
            m.insert(0, "shap")
        if self.lime_explainer is not None:
            m.insert(1 if self.shap_explainer is not None else 0, "lime")
        return m

    # ---- local explanations: return np.array of length n_features ----
    def shap_local(self, x):
        return _sv_fraud(self.shap_explainer.shap_values(np.asarray(x).reshape(1, -1)))[0]

    def lime_local(self, x, num_samples=2000, seed=None):
        if seed is not None:
            self.lime_explainer.random_state = np.random.RandomState(seed)
        exp = self.lime_explainer.explain_instance(
            np.asarray(x).ravel(), self.hybrid.predict_proba,
            num_features=len(self.names), num_samples=num_samples)
        out = np.zeros(len(self.names))
        for idx, w in exp.as_map()[1]:
            out[idx] = w
        return out

    def occlusion_local(self, x):
        """Probability drop when a feature is reset to the training mean (0 after scaling)."""
        x = np.asarray(x).ravel()
        base = self.hybrid.predict_proba(x.reshape(1, -1))[0, 1]
        M = np.tile(x, (len(x), 1))
        M[np.arange(len(x)), np.arange(len(x))] = 0.0
        return base - self.hybrid.predict_proba(M)[:, 1]

    def local(self, x, method="auto", top_k=8):
        if method == "auto":
            method = self.available[0]
        if method not in self.available:
            method = "occlusion"
        t = time.perf_counter()
        vec = {"shap": self.shap_local, "lime": self.lime_local,
               "occlusion": self.occlusion_local}[method](x)
        ms = (time.perf_counter() - t) * 1000
        order = np.argsort(-np.abs(vec))[:top_k]
        return {"method": method, "ms": round(ms, 1),
                "items": [(self.names[i], float(vec[i])) for i in order]}, vec

    # ---- global importance ----
    def global_importance(self, X, y=None):
        X = np.asarray(X)
        if self.shap_explainer is not None:
            vals = np.abs(_sv_fraud(self.shap_explainer.shap_values(X))).mean(0)
            return dict(zip(self.names, vals)), f"mean |SHAP| ({self.tree_name})"
        from sklearn.metrics import average_precision_score
        rng = np.random.default_rng(0)
        base = average_precision_score(y, self.hybrid.predict_proba(X)[:, 1])
        imp = []
        for j in range(X.shape[1]):
            drops = []
            for _ in range(3):
                Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
                drops.append(base - average_precision_score(y, self.hybrid.predict_proba(Xp)[:, 1]))
            imp.append(float(np.mean(drops)))
        return dict(zip(self.names, imp)), "permutation importance (hybrid, PR-AUC drop)"
