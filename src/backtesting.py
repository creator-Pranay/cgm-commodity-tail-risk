"""VaR backtests: Kupiec POF, Engle-Manganelli DQ, Basel traffic light, Acerbi-Szekely ES."""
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
    # No extra 1/T here: X'X is a sum over T observations, so it already carries
    # the sample-size scaling of the Wald statistic. Dividing again by T would
    # shrink the statistic wrongly.
    stat = float(beta @ xtx @ beta / (p * (1.0 - p)))
    k = X.shape[1]
    return {"DQ": stat, "df": k, "p_value": float(chi2.sf(stat, df=k))}


def es_backtest(loss: pd.Series, var_975: pd.Series, es: pd.Series, p: float = 0.025,
                n_boot: int = 5000, seed: int = 0, block_length: int = 5) -> dict:
    """Acerbi-Szekely Z2 test for 97.5% ES; H0: E[Z2] <= 0 (ES not understated).

    Z2 = 1/(T p) * sum_t L_t 1{L_t > VaR_t} / ES_t - 1.

    The p-value comes from a circular moving-block bootstrap under H0. The
    per-day terms are recentred to null mean p; contiguous blocks preserve
    short-range serial dependence, including clustered tail breaches.
    """
    df = pd.concat({"L": loss, "V": var_975, "E": es}, axis=1, join="inner").dropna()
    L, v, e = df["L"].to_numpy(), df["V"].to_numpy(), df["E"].to_numpy()
    term = np.where(L > v, L / np.where(e > 0, e, np.nan), 0.0)
    term = np.nan_to_num(term, nan=0.0)
    T = term.size
    z2 = float(term.sum() / (T * p) - 1.0)

    centred = term - term.mean() + p          # null mean is p, not 0
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    step = 500
    for s in range(0, n_boot, step):
        m = min(step, n_boot - s)
        n_blocks = int(np.ceil(T / block_length))
        starts = rng.integers(0, T, size=(m, n_blocks))
        offsets = np.arange(block_length)
        idx = ((starts[..., None] + offsets) % T).reshape(m, -1)[:, :T]
        draws[s:s + m] = centred[idx].sum(axis=1) / (T * p) - 1.0

    return {"T": T, "Z2": z2, "p_value": float((draws >= z2).mean()),
            "block_length": block_length,
            "exceed": int((L > v).sum()), "rate": float((L > v).mean())}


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
        # 97.5% VaR coverage and ES Z2 are separate tests: an ES is a tail mean,
        # so it has no fixed exceedance target of its own.
        k975 = kupiec(hits(actual, fc["VaR975"], 1 - 0.975), 1 - 0.975)
        es_sensitivity = {b: es_backtest(actual, fc["VaR975"], fc["ES"],
                                         seed=0, block_length=b)["p_value"]
                          for b in (1, 5, 10)}
        s = es_backtest(actual, fc["VaR975"], fc["ES"], seed=0, block_length=5)
        rows.append({
            "Model": name, "N": k["n"], "Breaches": k["hits"],
            "Obs. rate": k["observed_rate"],
            "Kupiec LR": k["LR"], "Kupiec p": k["p_value"],
            "DQ stat": d["DQ"], "DQ p": d["p_value"],
            "Basel hits (250d)": b["hits"], "Basel zone": b["zone"],
            "VaR97.5 breaches": k975["hits"], "VaR97.5 rate": k975["observed_rate"],
            "Kupiec p (97.5)": k975["p_value"],
            "ES exceed": s["exceed"], "ES Z2": s["Z2"], "ES Z2 p": s["p_value"],
            "ES Z2 p (b=1)": es_sensitivity[1],
            "ES Z2 p (b=5)": es_sensitivity[5],
            "ES Z2 p (b=10)": es_sensitivity[10],
        })
    return pd.DataFrame(rows)
