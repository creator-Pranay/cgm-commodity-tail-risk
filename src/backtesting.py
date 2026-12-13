"""VaR backtests: Kupiec POF, Engle-Manganelli DQ, Basel traffic light."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

P_VAR = 0.01


def hits(actual: pd.Series, var: pd.Series, p: float = P_VAR) -> pd.Series:
    """I_t = 1 if the realised loss exceeded the forecast VaR."""
    a, v = actual.align(var, join="inner")
    return (a > v).astype(int)


def kupiec(hit: pd.Series, p: float = P_VAR) -> dict:
    """Unconditional coverage LR test, H0: P(hit) = p.  Chi-square(1)."""
    n = len(hit)
    x = int(hit.sum())
    eps = 1e-12
    ph = np.clip(x / n, eps, 1 - eps)
    ll_null = (n - x) * np.log(1 - p) + x * np.log(p)
    ll_alt = (n - x) * np.log(1 - ph) + x * np.log(ph)
    lr = -2.0 * (ll_null - ll_alt)
    return {"n": n, "hits": x, "observed_rate": x / n, "LR": float(lr),
            "p_value": float(chi2.sf(lr, df=1))}


def dynamic_quantile(actual: pd.Series, var: pd.Series, p: float = P_VAR, lags: int = 4) -> dict:
    """Engle-Manganelli DQ test: regress H_t on a constant, 4 lagged hits and VaR_t.

    Wald statistic = b' (X'X) b / (p(1-p)) ~ chi2(k).
    """
    h = hits(actual, var, p)
    H = (h - p).to_numpy(dtype=float)
    v = var.reindex(h.index).to_numpy(dtype=float)
    rows, targets = [], []
    for t in range(lags, len(H)):
        rows.append([1.0] + [H[t - k] for k in range(1, lags + 1)] + [v[t]])
        targets.append(H[t])
    X = np.asarray(rows)
    y = np.asarray(targets)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    xtx = X.T @ X
    stat = float(beta @ xtx @ beta / (p * (1.0 - p)))
    k = X.shape[1]
    return {"DQ": stat, "df": k, "p_value": float(chi2.sf(stat, df=k))}


def basel_traffic_light(hit: pd.Series, window: int = 250) -> dict:
    """Count of 99% VaR breaches in the last `window` OOS days: 0-4 G, 5-9 Y, 10+ R."""
    n = int(hit.iloc[-window:].sum())
    zone = "Green" if n <= 4 else ("Yellow" if n <= 9 else "Red")
    return {"window": min(window, len(hit)), "hits": n, "zone": zone}


def evaluate(actual: pd.Series, forecasts: dict, p: float = P_VAR) -> pd.DataFrame:
    """Run all three tests for every model against the same actual loss series."""
    rows = []
    for name, fc in forecasts.items():
        h = hits(actual, fc["VaR"], p)
        k = kupiec(h, p)
        d = dynamic_quantile(actual, fc["VaR"], p)
        b = basel_traffic_light(h)
        rows.append({
            "Model": name, "N": k["n"], "Breaches": k["hits"],
            "Obs. rate": k["observed_rate"],
            "Kupiec LR": k["LR"], "Kupiec p": k["p_value"],
            "DQ stat": d["DQ"], "DQ p": d["p_value"],
            "Basel hits (250d)": b["hits"], "Basel zone": b["zone"],
        })
    return pd.DataFrame(rows)
