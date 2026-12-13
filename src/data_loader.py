"""Download, align and clean the 6-asset CGM book; build log returns and portfolio losses.

All forecasts in this project consume the loss series produced here.  Data are
adjusted closes from Yahoo Finance (continuous front-month futures where a
futures ticker is used), so the series are proxies, not deliverable contracts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

START = "2018-01-01"
CLIP = 0.50  # clip |daily log return| above 50% (futures-roll / bad-tick guard)

# Order matters: weights are applied in this order everywhere.
BOOK = {
    "CL=F": ("WTI Crude Oil Futures", 0.20),
    "NG=F": ("Henry Hub Natural Gas Futures", 0.15),
    "HG=F": ("Copper Futures", 0.15),
    "GC=F": ("Gold Futures", 0.15),
    "AUDUSD=X": ("AUD/USD FX", 0.15),
    "ZN=F": ("US 10Y T-Note Futures", 0.20),
}
TICKERS = list(BOOK)
WEIGHTS = np.array([BOOK[t][1] for t in TICKERS])
NAMES = [BOOK[t][0] for t in TICKERS]
NOTIONAL = 100_000_000.0  # USD


def download_prices(start: str = START, end: str | None = None) -> pd.DataFrame:
    """Adjusted close prices for the book, on one common trading calendar."""
    raw = yf.download(
        TICKERS, start=start, end=end, auto_adjust=True, progress=False, group_by="column"
    )
    if raw.empty:
        raise RuntimeError("yfinance returned no data; check the network / ticker names.")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    close = close.reindex(columns=TICKERS).astype(float)
    # Forward-fill holiday gaps (e.g. AUDUSD=X trades when NYMEX is closed), then drop
    # any leading rows where one series has not started yet.
    close = close.ffill().dropna()
    close.index = pd.to_datetime(close.index)
    # Yahoo occasionally appends a Saturday/Sunday row that repeats Friday's
    # futures settlements (only FX updates).  Drop those stale rows.
    close = close.loc[close.index.dayofweek < 5]
    return close


def build_portfolio(start: str = START, end: str | None = None,
                    clip: float | None = CLIP) -> dict:
    """Return prices, log returns, portfolio loss series and a cleaning log.

    `clip=None` returns the unclipped loss series (used only for the roll-guard
    sensitivity check in run_pipeline).
    """
    prices = download_prices(start, end)

    # Log returns need strictly positive prices.  WTI settled at -$37.63 on
    # 2020-04-20, so that observation (and the next day's) is undefined.  We drop
    # and log them rather than invent a replacement value.
    bad = ~np.isfinite(prices) | (prices <= 0)
    excluded = sorted({str(d.date()) for d in prices.index[bad.any(axis=1)]})
    rets = np.log(prices.where(prices > 0)).diff().dropna()

    clipped = rets.abs() > CLIP
    n_clipped = int(clipped.values.sum())
    clipped_dates = []
    if n_clipped:
        for r, c in zip(*np.where(clipped.values)):
            clipped_dates.append(
                f"{rets.index[r].date()} {rets.columns[c]} {rets.iat[r, c]:+.2f}"
            )
    rets_raw = rets.copy()                        # kept for the clip sensitivity check
    if clip is not None:
        rets = rets.clip(-clip, clip)

    pnl = (rets * WEIGHTS).sum(axis=1)          # portfolio simple daily P&L, decimal
    loss = -pnl                                   # positive = loss
    loss_unclipped = -(rets_raw * WEIGHTS).sum(axis=1)

    return {
        "prices": prices,
        "returns": rets,
        "pnl": pnl,
        "loss": loss,
        "loss_unclipped": loss_unclipped,
        "weights": WEIGHTS,
        "tickers": TICKERS,
        "names": NAMES,
        "notional": NOTIONAL,
        "start": prices.index[0],
        "end": prices.index[-1],
        "n_days": len(prices),
        "n_return_days": len(rets),
        "n_excluded_rows": len(prices.index) - 1 - len(rets),
        "n_clipped": n_clipped,
        "clipped_dates": clipped_dates,
        "excluded_dates": excluded,
    }


def ng_roll_audit(prices: pd.DataFrame, start: str = "2026-01-22",
                  end: str = "2026-02-05") -> pd.DataFrame:
    """Raw NG=F closes and log returns around the large 2026-01-29 move.

    The UNG column is an independent check: UNG holds the front gas contract, so a
    contract roll shows up in NG=F but not in UNG, while a real price move shows up
    in both.
    """
    s = prices["NG=F"].loc[start:end]
    lr = np.log(s).diff()
    out = pd.DataFrame({
        "NG=F close": s,
        "log return": lr,
        "% change": (np.exp(lr) - 1.0) * 100.0,
    })
    try:
        etf = yf.download("UNG", start=start, end=end, auto_adjust=True, progress=False)["Close"]
        etf = etf.squeeze()
        out["UNG % chg"] = (np.log(etf).diff() * 100.0).reindex(out.index)
    except Exception:
        out["UNG % chg"] = np.nan
    return out.rename_axis("Date").reset_index()


if __name__ == "__main__":
    p = build_portfolio()
    print(f"Prices {p['start'].date()} -> {p['end'].date()}, {p['n_days']} rows")
    print(f"Return rows: {p['n_return_days']}, clipped: {p['n_clipped']}")
    print(p["loss"].describe())
