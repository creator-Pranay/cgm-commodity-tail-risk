"""Euler risk decomposition and historical crisis replay."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data_loader import NAMES
from .risk_models import WINDOW

CRISES = {
    "2020 COVID oil crash": ("2020-03-01", "2020-04-30"),
    "2022 European gas shock": ("2022-02-20", "2022-08-31"),
    "2023 SVB rates shock": ("2023-03-01", "2023-03-31"),
}


def component_var(returns: pd.DataFrame, weights: np.ndarray, p: float = 0.99) -> pd.DataFrame:
    """Marginal / component VaR on the latest 500-day window (zero-mean Normal).

    Euler: sum_i CVaR_i = z * sigma_p = portfolio VaR, so the shares reconcile.
    """
    win = returns.iloc[-WINDOW:]
    cov = win.cov().to_numpy()
    w = np.asarray(weights, dtype=float)
    sigma_p = float(np.sqrt(w @ cov @ w))
    z = norm.ppf(p)
    mvar = (cov @ w) / sigma_p * z          # dVaR / dw_i
    cvar = w * mvar                          # Euler allocation
    total = z * sigma_p
    assert abs(cvar.sum() - total) < 1e-6 * max(total, 1.0), "Euler reconciliation failed"
    total_pct = total * 100
    df = pd.DataFrame({
        "Asset": NAMES,
        "Capital weight %": w * 100,
        "Standalone vol %": np.sqrt(np.diag(cov)) * 100,
        "Marginal VaR %": mvar * 100,
        "Component VaR %": cvar * 100,
    })
    df["Risk share %"] = df["Component VaR %"] / total_pct * 100
    df["Risk share - capital weight"] = df["Risk share %"] - df["Capital weight %"]
    df.attrs["total_var_pct"] = total_pct
    return df


def stress_tests(returns: pd.DataFrame, weights: np.ndarray, notional: float) -> pd.DataFrame:
    """Replay the $ book through three real stress windows."""
    w = np.asarray(weights, dtype=float)
    rows = []
    for label, (a, b) in CRISES.items():
        seg = returns.loc[a:b]
        if seg.empty:
            continue
        pnl_m = (seg @ w) * notional / 1e6          # $m per day
        contrib = (seg * w).sum() * notional / 1e6  # per-asset $m over the window
        rows.append({
            "Crisis": label,
            "Start": pd.Timestamp(a).date(),
            "End": pd.Timestamp(b).date(),
            "Days": len(seg),
            "Worst 1-day loss $m": -pnl_m.min(),
            "Cumulative P&L $m": pnl_m.sum(),
            "Largest loss contributor": NAMES[int(contrib.values.argmin())],
            "Contributor P&L $m": contrib.min(),
        })
    return pd.DataFrame(rows)
