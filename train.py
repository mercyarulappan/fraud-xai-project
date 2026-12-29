"""Train, balance, stack, evaluate and save everything.

  python train.py                       # synthetic data
  python train.py --data creditcard.csv --target Class   # your own CSV (all-numeric or mixed)
  python train.py --fast                # quicker smoke run
"""
import argparse, json, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

from src import models, plots, resample
from src.data import TARGET, generate_synthetic
from src.hybrid import HybridStack
from src.preprocess import Preprocessor

ART, REP = Path("artifacts"), Path("reports")


def metrics(name, balancing, y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(model=name, balancing=balancing, threshold=round(float(thr), 3),
                precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred),
                f1=f1_score(y, pred), roc_auc=roc_auc_score(y, p),
                pr_auc=average_precision_score(y, p), tn=tn, fp=fp, fn=fn, tp=tp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--target", default=TARGET)
    ap.add_argument("--n", type=int, default=40000); ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    ART.mkdir(exist_ok=True); REP.mkdir(exist_ok=True); Path("data").mkdir(exist_ok=True)
    if a.fast:
        models.CONFIG.update(rf_trees=60, gb_iter=100)
    folds = 3 if a.fast else 5

    # 1. data -----------------------------------------------------------------
    if a.data:
        df = pd.read_csv(a.data)
    else:
        df = generate_synthetic(a.n); df.to_csv("data/transactions.csv", index=False)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"data: {df.shape}, fraud rate {df[a.target].mean():.3%}")

    # 2. split BEFORE any resampling/scaling (prevents leakage) -------------------
    tr, te = train_test_split(df, test_size=0.25, stratify=df[a.target], random_state=42)
    ytr, yte = tr[a.target].values, te[a.target].values
    pre = Preprocessor().fit(tr.drop(columns=a.target))
    Xtr = pre.transform(tr.drop(columns=a.target)); Xte = pre.transform(te.drop(columns=a.target))
    feats = list(Xtr.columns)
    print("features:", len(feats), "| SMOTE backend:", resample.BACKEND, "| GB:", models.GB_NAME)

    # 3. imbalance ablation on Random Forest ------------------------------------
    t0 = time.time(); abl = []
    for label, factory, rs in [("none", models.make_rf, resample.no_resample),
                               ("class_weight", lambda: models.make_rf("balanced"), resample.no_resample),
                               ("SMOTE", models.make_rf, resample.smote_resample)]:
        Xr, yr = rs(Xtr.values, ytr, 42)
        p = factory().fit(Xr, yr).predict_proba(Xte.values)[:, 1]
        abl.append(metrics("Random Forest", label, yte, p))
    pd.DataFrame(abl).to_csv(REP / "imbalance_ablation.csv", index=False)

    # 4. hybrid stack (also yields the fitted base learners) ----------------------
    hybrid = HybridStack(models.BASE_FACTORIES, resample.smote_resample, n_splits=folds).fit(Xtr.values, ytr)
    prec, rec, thr = precision_recall_curve(ytr, hybrid.oof_proba_)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    best_thr = float(thr[np.argmax(f1s)])                # tuned on TRAIN out-of-fold, not on test
    low_thr = max(0.05, best_thr * 0.5)
    print(f"tuned threshold {best_thr:.3f} (suspicious band from {low_thr:.3f})")

    # 5. evaluate on untouched test set ------------------------------------------
    probs, rows = {}, []
    for name, m in hybrid.base_models.items():
        probs[name] = m.predict_proba(Xte.values)[:, 1]
        rows.append(metrics(name, "SMOTE", yte, probs[name]))
    ph = hybrid.predict_proba(Xte.values)[:, 1]; probs["Hybrid Stacking"] = ph
    rows.append(metrics("Hybrid Stacking @0.5", "SMOTE", yte, ph, 0.5))
    rows.append(metrics("Hybrid Stacking @tuned", "SMOTE", yte, ph, best_thr))
    res = pd.DataFrame(rows); res.to_csv(REP / "results.csv", index=False)

    plots.curves(yte, probs, REP / "roc_curves.png", REP / "pr_curves.png")
    cm = confusion_matrix(yte, (ph >= best_thr).astype(int))
    plots.confusion(cm, f"Hybrid @ threshold {best_thr:.2f}", REP / "confusion_matrix.png")
    plots.bar_compare(res, ["precision", "recall", "f1", "roc_auc", "pr_auc"], REP / "model_comparison.png")

    # 6. persist --------------------------------------------------------------------
    bg = Xtr.sample(min(500, len(Xtr)), random_state=0)
    shap_model = models.GB_NAME if models.HAS_XGB else "Random Forest"
    joblib.dump(dict(pre=pre, hybrid=hybrid, threshold=best_thr, suspicious_low=low_thr,
                     feature_names=feats, background=bg.values, shap_model=shap_model,
                     raw_columns=[c for c in df.columns if c != a.target]), ART / "bundle.joblib")
    te.to_csv(ART / "test_raw.csv", index=False)
    json.dump(dict(target=a.target, smote=resample.BACKEND, gb=models.GB_NAME, threshold=best_thr,
                   train_rows=len(tr), test_rows=len(te), train_seconds=round(time.time() - t0, 1)),
              open(ART / "meta.json", "w"), indent=2)

    show = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    print("\n== Imbalance ablation (Random Forest, threshold 0.5) ==")
    print(pd.DataFrame(abl)[["balancing"] + show].round(3).to_string(index=False))
    print("\n== Model comparison (test set) ==")
    print(res[["model", "threshold"] + show + ["fn", "fp"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
