"""Synthetic card-transaction generator (used when no real dataset is supplied).

Fraud probability depends on behavioural signals (spend deviation, night-time,
velocity, foreign/device change, risky merchants) plus noise, and ~15% of fraud
is a low-amount "card testing" pattern that is hard for simple models to catch.
"""
import numpy as np
import pandas as pd

CATEGORIES = ["grocery", "fuel", "restaurant", "electronics", "travel",
              "online_retail", "jewelry", "atm_cash", "utilities"]
CHANNELS = ["pos", "online", "mobile", "atm"]
CAT_EFFECT = {"electronics": 0.9, "jewelry": 1.2, "atm_cash": 0.8, "travel": 0.6,
              "online_retail": 0.4}
CHAN_EFFECT = {"online": 0.7, "mobile": 0.2, "atm": 0.3}
TARGET = "is_fraud"


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def generate_synthetic(n=40000, fraud_rate=0.025, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    amount = np.round(rng.lognormal(3.5, 1.0, n), 2)
    avg_spend = np.round(rng.lognormal(3.7, 0.5, n), 2)
    hp = np.array([1] * 6 + [3] * 3 + [6] * 10 + [5] * 3 + [2] * 2, dtype=float)
    hour = rng.choice(24, n, p=hp / hp.sum())
    merchant = rng.choice(CATEGORIES, n, p=[.2, .12, .15, .08, .05, .15, .03, .07, .15])
    channel = rng.choice(CHANNELS, n, p=[.45, .30, .20, .05])
    dist = np.round(rng.exponential(8, n), 1)
    txn24 = rng.poisson(2.5, n)
    age = rng.integers(30, 4000, n)
    foreign = (rng.random(n) < 0.04).astype(int)
    device = (rng.random(n) < 0.05).astype(int)

    night = (hour <= 5).astype(int)
    z = 1.8 * (1.2 * np.log((amount + 1) / (avg_spend + 1)) + 1.0 * night
         + 0.03 * np.minimum(dist, 100) + 0.30 * txn24 + 1.5 * foreign + 1.3 * device
         + np.array([CAT_EFFECT.get(m, 0) for m in merchant])
         + np.array([CHAN_EFFECT.get(c, 0) for c in channel])
         - 0.0004 * age) + rng.normal(0, 0.5, n)
    lo, hi = -30.0, 30.0                      # bisection for the intercept
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(z + mid).mean() > fraud_rate:
            hi = mid
        else:
            lo = mid
    y = (rng.random(n) < _sigmoid(z + (lo + hi) / 2)).astype(int)

    # card-testing pattern: tiny amounts, bursts of online attempts
    fr = np.where(y == 1)[0]
    sub = rng.choice(fr, int(0.15 * len(fr)), replace=False)
    amount[sub] = np.round(rng.uniform(1, 6, len(sub)), 2)
    txn24[sub] = rng.integers(8, 16, len(sub))
    channel[sub] = "online"

    return pd.DataFrame({
        "amount": amount, "hour": hour, "merchant_category": merchant,
        "channel": channel, "distance_from_home_km": dist, "txn_count_24h": txn24,
        "avg_spend_30d": avg_spend, "account_age_days": age,
        "is_foreign": foreign, "device_change": device, TARGET: y})
