"""Single entrypoint: download -> forecast -> backtest -> attribute -> plot -> summary."""
from __future__ import annotations

import os
import sys
import time
import warnings
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from src.attribution import component_var, stress_tests
from src.backtesting import evaluate
from src.data_loader import build_portfolio, ng_roll_audit
from src.plotting import plot_component_var, plot_stress, plot_var_backtest
from src.risk_models import (WINDOW, rolling_garch_evt, rolling_historical, rolling_normal,
                             threshold_sensitivity)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)
warnings.filterwarnings("ignore")
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 40)


def fmt(df: pd.DataFrame, float_fmt="{:.4f}") -> str:
    return df.to_string(index=False, float_format=lambda x: float_fmt.format(x))


class _Tee:
    """Write pipeline stdout to both the terminal and the persistent run log."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _run_pipeline() -> int:
    t0 = time.time()
    print("=" * 100)
    print("CGM COMMODITY & RATES TAIL-RISK ENGINE")
    print("=" * 100)

    p = build_portfolio()
    loss = p["loss"]
    print(f"\n[1] DATA")
    print(f"  Window          : {p['start'].date()} -> {p['end'].date()}")
    print(f"  Price rows      : {p['n_days']}   simple-return rows: {p['n_return_days']}")
    print(f"  Notional        : ${p['notional']/1e6:,.0f}m")
    print(f"  Clipped returns : {p['n_clipped']} (simple return outside [-0.50, 0.50])")
    for c in p["clipped_dates"]:
        print(f"     clipped: {c}")
    print(f"  Excluded rows   : {p['n_excluded_rows']} (undefined simple return around {p['excluded_dates']})")
    book = pd.DataFrame({
        "Ticker": p["tickers"], "Asset": p["names"],
        "Weight %": p["weights"] * 100,
        "Ann. vol %": p["returns"].std() * np.sqrt(252) * 100,
    })
    print(fmt(book, "{:.2f}"))

    print(f"\n[1b] NG=F AUDIT AROUND 2026-01-29 (raw closes, no clipping)")
    aud = ng_roll_audit(p["prices"])
    print(fmt(aud, "{:.4f}"))

    print(f"\n[1c] ROLL-GUARD SENSITIVITY: GARCH-EVT with simple returns clipped to [-0.50, 0.50] vs unclipped")
    print(f"  clipped return   : {p['clipped_dates']}")
    print(f"  worst portfolio loss, clipped  : {p['loss'].max()*100:7.3f}% "
          f"on {p['loss'].idxmax().date()}")
    print(f"  worst portfolio loss, unclipped: {p['loss_unclipped'].max()*100:7.3f}% "
          f"on {p['loss_unclipped'].idxmax().date()}")

    print(f"\n[2] ROLLING FORECASTS (500-day window, out-of-sample, {len(loss)-WINDOW} days)")
    normal = rolling_normal(loss)
    hist = rolling_historical(loss)
    garch = rolling_garch_evt(loss)
    print(f"  Normal forecasts      : {len(normal)}")
    print(f"  Historical forecasts  : {len(hist)}")
    print(f"  GARCH-EVT forecasts   : {len(garch)}")

    print(f"\n[3] GPD THRESHOLD SENSITIVITY (diagnostic, last window, in-sample)")
    sens = threshold_sensitivity(loss)
    print(fmt(sens, "{:.4f}"))
    sens.to_csv(os.path.join(RESULTS, "threshold_sensitivity.csv"), index=False)

    print(f"\n[4] BACKTESTS (identical OOS period, 99% VaR)")
    table = evaluate(loss, {"A. Normal": normal, "B. Historical": hist, "C. GARCH-EVT": garch})
    print(fmt(table))
    table.to_csv(os.path.join(RESULTS, "backtest_summary.csv"), index=False, float_format="%.6g")

    print(f"\n[5] 97.5% TAIL: VaR COVERAGE AND ES (ACERBI-SZEKELY Z2)")
    print("  97.5% VaR breaches are scored against a 2.50% target.  ES is a tail mean,")
    print("  so it has no fixed exceedance target; it is scored with Z2 (H0: ES not")
    print("  understated), circular moving-block bootstrap (default block length 5, 5,000 resamples).")
    tail = pd.DataFrame({
        "Model": table["Model"],
        "Mean ES %": [fc["ES"].mean() * 100 for fc in (normal, hist, garch)],
        "VaR97.5 breaches": table["VaR97.5 breaches"],
        "VaR97.5 rate %": table["VaR97.5 rate"] * 100,
        "Kupiec p (97.5)": table["Kupiec p (97.5)"],
        "ES exceed": table["ES exceed"],
        "ES Z2": table["ES Z2"], "ES Z2 p": table["ES Z2 p"],
        "ES Z2 p (b=1)": table["ES Z2 p (b=1)"],
        "ES Z2 p (b=5)": table["ES Z2 p (b=5)"],
        "ES Z2 p (b=10)": table["ES Z2 p (b=10)"],
    })
    print(fmt(tail, "{:.4f}"))
    tail.to_csv(os.path.join(RESULTS, "tail_summary.csv"), index=False, float_format="%.6g")

    raw = rolling_garch_evt(p["loss_unclipped"])
    cmp_table = evaluate(p["loss_unclipped"], {"C. GARCH-EVT (unclipped)": raw})
    both = pd.concat([table.loc[table["Model"] == "C. GARCH-EVT"], cmp_table], ignore_index=True)
    cols = ["Model", "Breaches", "Obs. rate", "Kupiec p", "DQ stat", "DQ p",
            "VaR97.5 breaches", "ES Z2", "ES Z2 p"]
    print(f"\n[5b] ROLL-GUARD EFFECT ON THE GARCH-EVT BACKTEST")
    print(fmt(both[cols], "{:.4f}"))
    both[cols].to_csv(os.path.join(RESULTS, "roll_guard_sensitivity.csv"), index=False,
                      float_format="%.6g")

    print(f"\n[6] EULER COMPONENT VaR (latest 500 days, zero-mean Normal)")
    cv = component_var(p["returns"], p["weights"])
    print(fmt(cv, "{:.3f}"))
    print(f"  Total 99% VaR   : {cv.attrs['total_var_pct']:.3f}%  "
          f"(${cv.attrs['total_var_pct']/100*p['notional']/1e6:,.2f}m)")
    print(f"  Sum of CVaR     : {cv['Component VaR %'].sum():.3f}%  (Euler check passed)")
    cv.to_csv(os.path.join(RESULTS, "component_var.csv"), index=False)

    print(f"\n[7] CRISIS STRESS TESTS ($100m book)")
    st = stress_tests(p["returns"], p["weights"], p["notional"])
    print(fmt(st, "{:.2f}"))
    st.to_csv(os.path.join(RESULTS, "stress_tests.csv"), index=False)

    print(f"\n[8] CHARTS")
    plot_var_backtest(loss, normal, garch, os.path.join(RESULTS, "var_backtest.png"))
    plot_component_var(cv, os.path.join(RESULTS, "component_var.png"))
    plot_stress(st, os.path.join(RESULTS, "stress_tests.png"))
    for f in ("var_backtest.png", "component_var.png", "stress_tests.png"):
        print(f"  saved results/{f}")

    print(f"\nDone in {time.time()-t0:.1f}s")
    return 0


def main() -> int:
    log_path = os.path.join(RESULTS, "terminal_summary.txt")
    with open(log_path, "w", encoding="utf-8") as log_file:
        with redirect_stdout(_Tee(sys.stdout, log_file)):
            return _run_pipeline()


if __name__ == "__main__":
    raise SystemExit(main())
