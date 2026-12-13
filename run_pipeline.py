"""Single entrypoint: download -> forecast -> backtest -> attribute -> plot -> summary."""
from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd

from src.attribution import component_var, stress_tests
from src.backtesting import evaluate
from src.data_loader import build_portfolio
from src.plotting import plot_component_var, plot_stress, plot_var_backtest
from src.risk_models import (WINDOW, rolling_garch_evt, rolling_historical, rolling_normal,
                             threshold_sensitivity)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS, exist_ok=True)
warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


def fmt(df: pd.DataFrame, float_fmt="{:.4f}") -> str:
    return df.to_string(index=False, float_format=lambda x: float_fmt.format(x))


def main() -> int:
    t0 = time.time()
    print("=" * 100)
    print("CGM COMMODITY & RATES TAIL-RISK ENGINE")
    print("=" * 100)

    p = build_portfolio()
    loss = p["loss"]
    print(f"\n[1] DATA")
    print(f"  Window          : {p['start'].date()} -> {p['end'].date()}")
    print(f"  Price rows      : {p['n_days']}   log-return rows: {p['n_return_days']}")
    print(f"  Notional        : ${p['notional']/1e6:,.0f}m")
    print(f"  Clipped returns : {p['n_clipped']} (|log r| > 0.50)")
    for c in p["clipped_dates"]:
        print(f"     clipped: {c}")
    print(f"  Excluded rows   : {p['n_excluded_rows']} (undefined log return on {p['excluded_dates']})")
    book = pd.DataFrame({
        "Ticker": p["tickers"], "Asset": p["names"],
        "Weight %": p["weights"] * 100,
        "Ann. vol %": p["returns"].std() * np.sqrt(252) * 100,
    })
    print(fmt(book, "{:.2f}"))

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
    table.to_csv(os.path.join(RESULTS, "backtest_summary.csv"), index=False)

    print(f"\n[5] ES (97.5%) REALISED VS FORECAST")
    for name, fc in [("A. Normal", normal), ("B. Historical", hist), ("C. GARCH-EVT", garch)]:
        a, f = loss.align(fc["ES"], join="inner")
        br = a > f
        print(f"  {name:<14} mean ES {f.mean()*100:6.3f}%  ES exceedances {int(br.sum()):4d} "
              f"({br.mean()*100:.2f}% vs 2.50% target)")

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


if __name__ == "__main__":
    raise SystemExit(main())
