# CGM Commodity & Rates Tail-Risk Engine

A compact, reproducible market-risk engine for a $100m six-asset Commodities & Global
Markets book. It produces strictly out-of-sample 1-day 99% VaR and **FRTB-inspired**
97.5% Expected Shortfall forecasts from three models, tests them statistically, decomposes
risk by asset, and replays three historical crises.

**Research question.** On a diversified commodity and rates book, does a GARCH(1,1)
conditional-volatility model with a Generalized Pareto tail beat Normal and Historical
Simulation VaR out of sample — in unconditional coverage, in breach clustering, and in
ES level at the same 99% VaR breach rate?

**Short answer from the regenerated data.** GARCH-EVT has 24 breaches in 1,830 days and passes Kupiec (p = 0.201). Its DQ statistic (16.37) is substantially below Historical (98.41) and Normal (249.71); it does not reject at the 1% level (p = 0.0119) but rejects at 5%, indicating residual clustering. GARCH-EVT has a lower mean 97.5% ES than Historical Simulation (2.648% vs. 2.843%) at a similar 99% VaR breach rate (24 vs. 25 breaches). The block-bootstrap ES sensitivity is reported below.

> 97.5% ES is described as **FRTB-inspired**, not FRTB-compliant. See limitations.

---

## 1. Book and data

Adjusted daily closes from Yahoo Finance (`yfinance`), **2018-01-02 to 2026-12-16**,
2,333 price rows, 2,330 simple-return rows, 500-day estimation window. Exact aligned adjusted-close inputs are pinned in [`data/prices_snapshot.csv`](data/prices_snapshot.csv).

The portfolio is a **daily-rebalanced $100m target-weight book**: simple returns are clipped to `[-0.50, 0.50]`, combined as `R_p,t = Σ w_i R_i,t`, and loss is `L_t = -R_p,t`.

| Ticker | Asset | Weight | Ann. vol (full sample) |
|---|---|---|---|
| `CL=F` | WTI Crude Oil Futures | 20% | 47.62% |
| `NG=F` | Henry Hub Natural Gas Futures | 15% | 70.28% |
| `HG=F` | Copper Futures | 15% | 24.90% |
| `GC=F` | Gold Futures | 15% | 17.58% |
| `AUDUSD=X` | AUD/USD FX | 15% | 9.94% |
| `ZN=F` | US 10Y T-Note Futures | 20% | 5.55% |

Cleaning decisions, all logged by the pipeline:

- Portfolio loss is `L_t = -Σ w_i R_{i,t}`, where `R_i` is the simple daily return.
- No return exceeded the `[-0.50, 0.50]` guard in this run. The 2026-01-29 NG=F simple return is −47.48%, so it is not clipped. See the roll audit below.
- **Two dropped return rows:** WTI settled at **-$37.63 on 2020-04-20**, so the simple return is undefined on that date and the next day's return has an invalid base price.
- **Weekend rows dropped:** Yahoo sometimes appends a stale Saturday/Sunday row that
  repeats Friday's futures settlements.
- Holiday gaps forward-filled, then leading rows with a missing series dropped.

### 1.1 The 2026-01-29 natural-gas move may include a roll discontinuity

Yahoo `NG=F` is a *continuous front-month* series, so when the front contract changes, the
series jumps by the price gap between the two contracts. The pipeline prints this table
(`[1b]`), raw prices, no clipping:

| Date | `NG=F` close | simple return | `NG=F` % chg | UNG % chg |
|---|---|---|---|---|
| 2026-01-23 | 5.275 | +0.0456 | +4.56% | +4.02% |
| 2026-01-26 | 6.800 | +0.2891 | +28.91% | +6.16% |
| 2026-01-28 | 7.460 | +0.0728 | +7.28% | −1.16% |
| **2026-01-29** | **3.918** | **−0.4748** | **−47.48%** | **+3.65%** |
| 2026-01-30 | 4.354 | +0.1113 | +11.13% | +12.22% |
| 2026-02-02 | 3.237 | −0.2565 | −25.65% | −24.85% |

**Interpretation.** Yahoo Finance's `NG=F` is a spliced front-month series. On 2026-01-29 it fell 47.48% while UNG rose 3.65%; combined with late-January NYMEX expiry timing, this divergence suggests a contract-roll discontinuity. It is not definitive contract-level proof because UNG and the continuous series can have different exposures and roll mechanics. The 0.50 simple-return guard does not clip the 47.48% move.

**Effect on results.** Running
GARCH-EVT on clipped versus unclipped returns (`[5b]`, saved to
`results/roll_guard_sensitivity.csv`):

| Variant | 99% breaches | Kupiec p | DQ stat | DQ p | 97.5% breaches | ES Z2 | ES Z2 p |
|---|---|---|---|---|---|---|---|
| Clip at 0.50 | 24 | 0.2012 | 16.37 | 0.0119 | 52 | 0.2020 | 0.1380 |
| Unclipped | 24 | 0.2012 | 16.37 | 0.0119 | 52 | 0.2020 | 0.1380 |

No observations crossed the guard in this run, so clipped and unclipped results are identical. The largest positive portfolio loss is 7.95% on 2020-03-18.

## 2. Model set

All forecasts use only data up to `t-1` (500-day rolling window, 1,830 forecasts,
**2019-12-04 to 2026-12-16**).

| | Model | VaR | ES (97.5%) |
|---|---|---|---|
| A | Parametric Normal | `μ_t + σ_t Φ⁻¹(0.99)` on the rolling window | analytical Normal ES |
| B | Historical Simulation | empirical 99th percentile of trailing losses | mean of losses ≥ 97.5th percentile |
| C | GARCH(1,1) + EVT | zero-mean GARCH(1,1) (refit every 20 days, filtered daily) × GPD tail quantile of standardised losses (90th-percentile threshold) | GPD tail ES, scaled by `σ̂_{t+1}` |

GPD shape is bounded to `ξ ∈ [-0.4, 0.85]` so the ES stays finite.

---

## 3. Backtest results (identical out-of-sample period)

| Model | N | Breaches | Obs. rate | Kupiec LR | Kupiec p | DQ stat | DQ p | Basel hits (250d) | Zone |
|---|---|---|---|---|---|---|---|---|---|
| A. Normal | 1830 | 34 | 1.86% | 10.86 | 0.0010 | 249.71 | 0.0000 | 4 | Green |
| B. Historical | 1830 | 25 | 1.37% | 2.22 | 0.1359 | 98.41 | 0.0000 | 3 | Green |
| C. GARCH-EVT | 1830 | 24 | 1.31% | 1.63 | 0.2012 | 16.37 | 0.0119 | 4 | Green |

**DQ scaling.** The Wald statistic is `β'(X'X)β / (p(1−p))` with no extra `1/T`. `X'X` is
a sum over `T` rows, so the sample-size scaling is already inside it; dividing again would
shrink the statistic and would not be the Engle–Manganelli test.

- **Unconditional coverage.** Normal is rejected (34 breaches vs about 18 expected, p = 0.0010). Historical and GARCH-EVT pass Kupiec (25 and 24 breaches).
- **Clustering.** All three fail the DQ test at 5%, but GARCH-EVT's statistic is 6× smaller
  than Historical Simulation's (16.37 vs 98.41): a large part of its breach clustering is
  removed by the conditional variance, not all of it.
- **Basel traffic light.** All three are Green on the latest 250 days.

### 3.1 The 97.5% tail: VaR coverage and ES, scored separately

An ES is a *conditional tail mean*, not a quantile, so it has **no 2.50% exceedance
target**. A loss above 97.5% ES is a rarer, larger event than a loss above 97.5% VaR.
Only the 97.5% VaR has the 2.50% target, and it is tested with Kupiec.

| Model | Mean ES | VaR97.5 breaches | VaR97.5 rate | Kupiec p (97.5) | ES exceed | ES Z2 | ES Z2 p (b=5) | p (b=1) | p (b=10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A. Normal | 2.430% | 50 | 2.73% | 0.531 | 50 | 0.461 | 0.0602 | 0.0246 | 0.0896 |
| B. Historical | 2.843% | 54 | 2.95% | 0.230 | 54 | 0.307 | 0.1116 | 0.0634 | 0.1330 |
| C. GARCH-EVT | 2.648% | 52 | 2.84% | 0.360 | 52 | 0.202 | 0.1380 | 0.1234 | 0.1598 |

**ES test.** Acerbi–Székely Z2 at α = 0.975, `p = 0.025`:

$$Z_2 = \frac{1}{T p}\sum_{t=1}^{T} \frac{L_t \, \mathbf{1}\{L_t > VaR_{0.975,t}\}}{ES_{0.975,t}} - 1$$

with `H0: E[Z2] ≤ 0` (the ES is not understated). The p-value uses a circular moving-block bootstrap: per-day terms are recentred to null mean `p`, then 5,000 contiguous blocks are sampled with wraparound. The default block length is 5 trading days; sensitivity across lengths 1, 5, and 10 is shown in the table. VaR coverage at 97.5% is scored separately with Kupiec.

At the default block length of 5, none of the ES specifications is rejected at 5%; the Normal result is borderline (p = 0.0602). Block-length sensitivity is material for Normal (p = 0.0246, 0.0602, 0.0896 for b=1,5,10), while Historical is not rejected across these choices. The 97.5% VaR coverage p-values are shown in the table.

All numbers in this section come from `results/backtest_summary.csv` and
`results/tail_summary.csv`.

**GPD threshold sensitivity** (in-sample diagnostic, last window). The shape parameter is
stable around zero, which keeps the tail close to exponential and the ES finite:

| Threshold | u | ξ | β | Exceedances |
|---|---|---|---|---|
| 85th | 0.835 | +0.018 | 0.665 | 75 |
| 90th | 1.032 | −0.131 | 0.866 | 50 |
| 95th | 1.657 | +0.102 | 0.556 | 25 |

![VaR backtest](results/var_backtest.png)

---

## 4. Risk attribution (latest 500 days, zero-mean Normal)

Marginal VaR `∂VaR/∂w_i = (Σw)_i / σ_p · z`, component VaR `CVaR_i = w_i · MVaR_i`.
Euler reconciliation holds by construction: `Σ CVaR_i = 2.469% = total VaR`
(asserted to `1e-6` in code), i.e. **$2.47m** on the $100m book.

| Asset | Capital weight | Standalone vol | Marginal VaR | Component VaR | Risk share | Risk share − weight |
|---|---|---|---|---|---|---|
| WTI Crude Oil | 20.0% | 2.919% | 3.815% | 0.763% | 30.90% | +10.90 pp |
| Henry Hub Gas | 15.0% | 4.948% | 8.548% | 1.282% | 51.93% | +36.93 pp |
| Copper | 15.0% | 2.073% | 1.526% | 0.229% | 9.27% | −5.73 pp |
| Gold | 15.0% | 1.588% | 1.229% | 0.184% | 7.46% | −7.54 pp |
| AUD/USD | 15.0% | 0.595% | 0.197% | 0.030% | 1.20% | −13.80 pp |
| US 10Y T-Note | 20.0% | 0.304% | −0.094% | −0.019% | −0.76% | −20.76 pp |

Two assets (WTI + Gas) carry **82.8% of the risk on 35% of the capital**. The T-note leg
has a *negative* component VaR: it is a net hedge against the book in this window.

![Component VaR](results/component_var.png)

---

## 5. Crisis stress replay ($100m book)

| Crisis | Window | Days | Worst 1-day loss | Cumulative P&L | Largest loss contributor |
|---|---|---|---|---|---|
| 2020 COVID oil crash | 2020-03-01 → 2020-04-30 | 42 | **$7.95m** | +$5.26m | Copper (−$0.49m) |
| 2022 European gas shock | 2022-02-20 → 2022-08-31 | 138 | **$3.64m** | +$7.60m | Copper (−$3.44m) |
| 2023 SVB rates shock | 2023-03-01 → 2023-03-31 | 23 | **$1.96m** | −$1.13m | Henry Hub Gas (−$2.66m) |

All three stress windows show the cumulative P&L and worst single-day loss under the daily-rebalanced target-weight convention. The $7.95m COVID-window loss is about 3.2× the current 99% VaR ($2.47m).

![Stress tests](results/stress_tests.png)

---

## 6. Model limitations

- **Daily rebalancing.** Fixed target weights imply daily rebalancing; the analysis does not model trading costs or intraday execution.
- **Linear futures proxy.** Continuous front-month adjusted closes (`CL=F`, `NG=F`, `HG=F`,
  `GC=F`, `ZN=F`) are used instead of a full contract-by-contract roll with roll yield and
  roll-date slippage. Futures are margined, so "loss" is P&L on notional, not cash
  invested. The AUD/USD leg is spot FX, not a forward.
- **Univariate portfolio GARCH.** Volatility is modelled on the *portfolio* loss series,
  so the GARCH-EVT model has no cross-asset covariance dynamics and cannot produce an
  asset-level GARCH VaR. A DCC-GARCH or a copula model would. The Euler decomposition is
  therefore Normal-based, while the tail model is not — the two views are not
  numerically consistent with each other.
- **ES test strength.** The 97.5% ES is backtested with Acerbi–Székely Z2 and a bootstrap
  p-value, which is a marginal (single-quantile) test, not the joint loss/score test.
  Component VaR is not backtested at all.
- **Tail and refit approximations.** GPD threshold choice is a bias-variance trade-off;
  the threshold is the 90th percentile and the shape is bounded to `ξ ∈ [-0.4, 0.85]`.
  GARCH parameters are refit every 20 days and may be stale after regime breaks. The 500-day window (≈2 years) is short
  enough to adapt and long enough to include only 5 independent 99% tail events'
  worth of scale information, which is why the DQ test still fails.
- **Roll guard and data artefacts.** The simple-return guard does not identify all futures roll artifacts; this run had no clipped observations. Holiday gaps are forward-filled, and two return rows around the negative WTI price are dropped. Transaction costs, funding and liquidity are zero by
  assumption.

---

## 7. Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py       # downloads data, prints all tables, writes results/
```

Runtime is about 5 seconds after the download. Outputs: `results/backtest_summary.csv`,
`results/tail_summary.csv`, `results/roll_guard_sensitivity.csv`,
`results/component_var.csv`, `results/stress_tests.csv`,
`results/threshold_sensitivity.csv`, three PNG charts, and the full printed log in
`results/terminal_summary.txt`.
