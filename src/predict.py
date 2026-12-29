"""Score one raw transaction: verdict + risk score + explanation + latency."""
import time
import pandas as pd


def score(bundle, explainer, raw: dict, method="auto", top_k=8):
    t0 = time.perf_counter()
    row = pd.DataFrame([raw])[bundle["raw_columns"]]
    pre = bundle["pre"]
    xs = pre.transform(row).values[0]
    eng = pre.engineered(row).iloc[0]
    p = float(bundle["hybrid"].predict_proba(xs.reshape(1, -1))[0, 1])
    verdict = ("Fraudulent" if p >= bundle["threshold"]
               else "Suspicious" if p >= bundle["suspicious_low"] else "Legitimate")
    expl, _ = explainer.local(xs, method=method, top_k=top_k)
    expl["items"] = [dict(feature=f, contribution=c, value=float(eng[f])) for f, c in expl["items"]]
    return dict(probability=p, verdict=verdict, explanation=expl,
                threshold=bundle["threshold"], suspicious_low=bundle["suspicious_low"],
                total_ms=round((time.perf_counter() - t0) * 1000, 1))
