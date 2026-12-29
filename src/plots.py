import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


def curves(y, probs: dict, path_roc, path_pr):
    for kind, path in (("roc", path_roc), ("pr", path_pr)):
        plt.figure(figsize=(6, 5))
        for name, p in probs.items():
            if kind == "roc":
                a, b, _ = roc_curve(y, p); plt.plot(a, b, label=name)
            else:
                pr, rc, _ = precision_recall_curve(y, p); plt.plot(rc, pr, label=name)
        if kind == "roc":
            plt.plot([0, 1], [0, 1], "k--", lw=0.8); plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curves")
        else:
            plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall curves")
        plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def confusion(cm, title, path):
    plt.figure(figsize=(4.2, 3.8))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks([0, 1], ["Legit", "Fraud"]); plt.yticks([0, 1], ["Legit", "Fraud"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(title, fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def bar_compare(df, metric_cols, path):
    ax = df.set_index("model")[metric_cols].plot.bar(figsize=(8, 4.5), rot=20)
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    plt.title("Model comparison"); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def contrib_bars(items, title, path):
    names = [n for n, _ in items][::-1]; vals = [v for _, v in items][::-1]
    plt.figure(figsize=(6.5, 3.8))
    plt.barh(names, vals, color=["#c0392b" if v > 0 else "#2e8b57" for v in vals])
    plt.axvline(0, color="k", lw=0.8); plt.title(title, fontsize=10)
    plt.xlabel("Contribution to fraud score (red = towards fraud)")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def importance_bars(imp: dict, subtitle, path, top=15):
    items = sorted(imp.items(), key=lambda kv: kv[1])[-top:]
    plt.figure(figsize=(6.5, 5))
    plt.barh([k for k, _ in items], [v for _, v in items], color="#34578f")
    plt.title(f"Global feature importance\n{subtitle}", fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
