"""Global + local explanations and a SHAP-vs-LIME comparison on test-set fraud cases.

  python explain_report.py
"""
import time
from pathlib import Path
import joblib, numpy as np, pandas as pd

from src import plots
from src.explain import Explainer

REP = Path("reports")
bundle = joblib.load("artifacts/bundle.joblib")
test = pd.read_csv("artifacts/test_raw.csv")
target = [c for c in test.columns if c not in bundle["raw_columns"]][0]
pre, hybrid, names = bundle["pre"], bundle["hybrid"], bundle["feature_names"]
Xte = pre.transform(test[bundle["raw_columns"]]).values
yte = test[target].values
ex = Explainer(bundle)
print("explanation methods available:", ex.available)

# global ------------------------------------------------------------------------
rng = np.random.default_rng(0)
sub = rng.choice(len(Xte), min(2000, len(Xte)), replace=False)
imp, label = ex.global_importance(Xte[sub], yte[sub])
plots.importance_bars(imp, label, REP / "global_importance.png")
pd.Series(imp).sort_values(ascending=False).to_csv(REP / "global_importance.csv", header=["importance"])

# local: caught fraud cases ------------------------------------------------------
p = hybrid.predict_proba(Xte)[:, 1]
caught = np.where((yte == 1) & (p >= bundle["threshold"]))[0]
cases = caught[:30]
print(f"explaining {len(cases)} correctly-flagged fraud transactions")

def topk(vec, k=5):
    return set(np.argsort(-np.abs(vec))[:k])

rows = []
for i in cases:
    r = {"test_index": int(i), "risk_score": round(float(p[i]), 3)}
    vecs = {}
    for m in ex.available:
        t = time.perf_counter(); vecs[m] = getattr(ex, f"{m}_local")(Xte[i]); r[f"{m}_ms"] = round((time.perf_counter() - t) * 1000, 1)
    if "lime" in vecs:                                   # LIME stability: same case, different random seed
        r["lime_stability_top5"] = len(topk(vecs["lime"]) & topk(ex.lime_local(Xte[i], seed=7))) / 5
    if "shap" in vecs and "lime" in vecs:
        r["shap_lime_top5_overlap"] = len(topk(vecs["shap"]) & topk(vecs["lime"])) / 5
    if "shap" in vecs:
        r["shap_occl_top5_overlap"] = len(topk(vecs["shap"]) & topk(vecs["occlusion"])) / 5
    rows.append(r)
    if len(rows) <= 3:                                   # save example plots
        for m, v in vecs.items():
            order = np.argsort(-np.abs(v))[:8]
            plots.contrib_bars([(names[j], float(v[j])) for j in order],
                               f"{m.upper()} - fraud case #{i} (risk {p[i]:.2f})", REP / f"local_{m}_case{len(rows)}.png")
cmp = pd.DataFrame(rows); cmp.to_csv(REP / "xai_comparison_cases.csv", index=False)
summary = cmp.drop(columns=["test_index", "risk_score"]).mean().round(3)
summary.to_csv(REP / "xai_comparison_summary.csv", header=["mean"])
print(summary.to_string())
