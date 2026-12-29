"""Analyst dashboard.  python app.py  ->  http://127.0.0.1:5000"""
import json
from pathlib import Path
import joblib, pandas as pd
from flask import Flask, jsonify, render_template, request

from src.data import CATEGORIES, CHANNELS
from src.explain import Explainer
from src.predict import score

app = Flask(__name__)
bundle = joblib.load("artifacts/bundle.joblib")
explainer = Explainer(bundle)
meta = json.load(open("artifacts/meta.json"))
test = pd.read_csv("artifacts/test_raw.csv")
results = pd.read_csv("reports/results.csv").round(3) if Path("reports/results.csv").exists() else None
FIELDS = bundle["raw_columns"]
DEFAULT = dict(amount=45.0, hour=14, merchant_category="grocery", channel="pos",
               distance_from_home_km=3.0, txn_count_24h=2, avg_spend_30d=60.0,
               account_age_days=900, is_foreign=0, device_change=0)


def _sample(kind):
    pool = test[test[meta["target"]] == (1 if kind == "fraud" else 0)]
    return pool.sample(1).iloc[0][FIELDS].to_dict()


def _coerce(form):
    out = {}
    for f in FIELDS:
        v = form.get(f, DEFAULT.get(f))
        out[f] = v if f in ("merchant_category", "channel") else float(v)
    return out


@app.route("/", methods=["GET", "POST"])
def index():
    values, result = dict(DEFAULT), None
    method = request.values.get("method", "auto")
    if request.args.get("sample") in ("fraud", "legit"):
        values = _sample(request.args["sample"])
    elif request.method == "POST":
        values = _coerce(request.form)
        result = score(bundle, explainer, values, method=method)
        mx = max([abs(i["contribution"]) for i in result["explanation"]["items"]] or [1]) or 1
        for i in result["explanation"]["items"]:
            i["width"] = round(abs(i["contribution"]) / mx * 100)
    return render_template("index.html", v=values, result=result, cats=CATEGORIES, chans=CHANNELS,
                           methods=["auto"] + explainer.available, method=method, meta=meta,
                           results=None if results is None else results.to_dict("records"))


@app.post("/api/predict")
def api():
    body = request.get_json(force=True)
    res = score(bundle, explainer, {**DEFAULT, **body}, method=body.get("method", "auto"))
    return jsonify(res)


if __name__ == "__main__":
    app.run(debug=False)
