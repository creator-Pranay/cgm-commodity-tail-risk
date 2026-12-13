# CGM Commodity & Rates Tail-Risk Engine

A compact, reproducible market-risk engine for a $100m six-asset Commodities & Global
Markets book. It produces strictly out-of-sample 1-day 99% VaR and **FRTB-inspired**
97.5% Expected Shortfall forecasts from three models, tests them statistically, decomposes
risk by asset, and replays three historical crises.

**Research question.** On a diversified commodity and rates book, does a GARCH(1,1)
conditional-volatility model with a Generalized Pareto tail beat Normal and Historical
Simulation VaR out of sample — in unconditional coverage, in breach clustering, and in
capital efficiency?

**Short answer from the data.** No, not on breach count: GARCH-EVT and Historical
Simulation both produce 24 breaches in 1,827 days, and both pass Kupiec. GARCH-EVT is the
only model that meaningfully reduces breach *clustering* (DQ p = 0.012 versus 0.000 for
the other two), and it does so with a mean VaR 0.02 percentage points below Historical
Simulation. The Normal model is rejected. The Acerbi–Székely ES test rejects the Normal
model's 97.5% ES (Z2 p = 0.008) but not Historical (p = 0.055) or GARCH-EVT (p = 0.109).

> 97.5% ES is described as **FRTB-inspired**, not FRTB-compliant. See limitations.

---

## 1. Book and data

Adjusted daily closes from Yahoo Finance (`yfinance`), **2018-01-02 to 2026-12-11**,
2,330 price rows, 2,327 log-return rows, 500-day estimation window.

| Ticker | Asset | Weight | Ann. vol (full sample) |
|---|---|---|---|
| `CL=F` | WTI Crude Oil Futures | 20% | 47.39% |
| `NG=F` | Henry Hub Natural Gas Futures | 15% | 69.76% |
| `HG=F` | Copper Futures | 15% | 25.17% |
| `GC=F` | Gold Futures | 15% | 17.61% |
| `AUDUSD=X` | AUD/USD FX | 15% | 9.94% |
| `ZN=F` | US 10Y T-Note Futures | 20% | 5.55% |

Cleaning decisions, all logged by the pipeline:

- Portfolio loss is `L_t = -Σ w_i r_{i,t}`, positive value = loss.
- **One clipped return:** `2026-01-29 NG=F -0.64` (|log return| > 0.50, roll guard). See
  the roll audit below.
- **Two dropped rows:** WTI settled at **-$37.63 on 2020-04-20**, so its log return is
  undefined; 2020-04-20 and 2020-04-21 are excluded rather than patched.
- **Weekend rows dropped:** Yahoo sometimes appends a stale Saturday/Sunday row that
  repeats Friday's futures settlements.
- Holiday gaps forward-filled, then leading rows with a missing series dropped.

### 1.1 The 2026-01-29 natural-gas move is a contract roll, not a loss

Yahoo `NG=F` is a *continuous front-month* series, so when the front contract changes, the
series jumps by the price gap between the two contracts. The pipeline prints this table
(`[1b]`), raw prices, no clipping:

| Date | `NG=F` close | log return | `NG=F` % chg | UNG % chg |
|---|---|---|---|---|
| 2026-01-23 | 5.275 | +0.0446 | +4.56% | +3.94% |
| 2026-01-26 | 6.800 | +0.2539 | +28.91% | +5.97% |
| 2026-01-28 | 7.460 | +0.0702 | +7.28% | −1.16% |
| **2026-01-29** | **3.918** | **−0.6440** | **−47.48%** | **+3.58%** |
| 2026-01-30 | 4.354 | +0.1055 | +11.13% | +11.53% |
| 2026-02-02 | 3.237 | −0.2964 | −25.65% | −28.57% |

**Finding.** On 2026-01-29 the continuous series fell 47.5% while `UNG` — an ETF that holds
the front gas contract — *rose* 3.6%. A real price move cannot go in two directions on the
same day, so the −47.5% is the Feb-to-Mar contract roll: February spiked to $7.46 into
expiry (a squeeze), then the series switched to March at $3.92. The adjacent moves
(+28.9% on 2026-01-26, +11.5% on 2026-01-30) do appear in `UNG` and are real market moves,
not artefacts. The 2026-02-02 −25.7% also appears in `UNG` (−28.6%), so it is a genuine
sell-off and is **not** clipped.

**Effect on results.** The roll guard is almost irrelevant to the conclusions. Running
GARCH-EVT on clipped versus unclipped returns (`[5b]`, saved to
`results/roll_guard_sensitivity.csv`):

| Variant | 99% breaches | Kupiec p | DQ stat | DQ p | 97.5% breaches | ES Z2 | ES Z2 p |
|---|---|---|---|---|---|---|---|
| Clip at 0.50 | 24 | 0.1987 | 16.36 | 0.0120 | 52 | 0.2143 | 0.1086 |
| Unclipped | 24 | 0.1987 | 16.44 | 0.0116 | 52 | 0.2190 | 0.1056 |

One day of one asset (15% weight) moves the DQ statistic by 0.08 and the ES p-value by
0.003. The worst portfolio loss in the whole sample is the same in both variants
(−7.94%, 2020-04-22), because COVID is a larger loss than the rolled gas day.

---

## 2. Model set

All forecasts use only data up to `t-1` (500-day rolling window, 1,827 forecasts,
**2019-12-04 to 2026-12-11**).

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
| A. Normal | 1827 | 38 | 2.08% | 16.41 | 0.0001 | 235.05 | 0.0000 | 4 | Green |
| B. Historical | 1827 | 24 | 1.31% | 1.65 | 0.1987 | 99.86 | 0.0000 | 3 | Green |
| C. GARCH-EVT | 1827 | 24 | 1.31% | 1.65 | 0.1987 | 16.36 | 0.0120 | 4 | Green |

**DQ scaling.** The Wald statistic is `β'(X'X)β / (p(1−p))` with no extra `1/T`. `X'X` is
a sum over `T` rows, so the sample-size scaling is already inside it; dividing again would
shrink the statistic and would not be the Engle–Manganelli test.

- **Unconditional coverage.** Normal is rejected (38 breaches vs 18 expected, p = 0.0001).
  Historical and GARCH-EVT are conservative (24 breaches) and both pass Kupiec.
- **Clustering.** All three fail the DQ test at 5%, but GARCH-EVT's statistic is 6× smaller
  than Historical Simulation's (16.4 vs 99.9): a large part of its breach clustering is
  removed by the conditional variance, not all of it.
- **Basel traffic light.** All three are Green on the latest 250 days.

### 3.1 The 97.5% tail: VaR coverage and ES, scored separately

An ES is a *conditional tail mean*, not a quantile, so it has **no 2.50% exceedance
target**. A loss above 97.5% ES is a rarer, larger event than a loss above 97.5% VaR.
Only the 97.5% VaR has the 2.50% target, and it is tested with Kupiec.

| Model | Mean ES | VaR97.5 breaches | VaR97.5 rate | Kupiec p (97.5) | Losses above ES | ES Z2 | ES Z2 p |
|---|---|---|---|---|---|---|---|
| A. Normal | 2.446% | 55 | 3.01% | 0.176 | 55 | 0.633 | 0.0076 |
| B. Historical | 3.018% | 55 | 3.01% | 0.176 | 55 | 0.329 | 0.0554 |
| C. GARCH-EVT | 2.775% | 52 | 2.85% | 0.354 | 52 | 0.214 | 0.1086 |

**ES test.** Acerbi–Székely Z2 at α = 0.975, `p = 0.025`:

$$Z_2 = \frac{1}{T p}\sum_{t=1}^{T} \frac{L_t \, \mathbf{1}\{L_t > VaR_{0.975,t}\}}{ES_{0.975,t}} - 1$$

with `H0: E[Z2] ≤ 0` (the ES is not understated). The p-value is a bootstrap: the per-day
terms `L_t 1{L_t > VaR_t} / ES_t` have null mean `p`, so they are recentred to `p` and
resampled 5,000 times with replacement (fixed seed). This keeps the sample variance and
breach clustering but sets the mean under H0. Limitation: it is an i.i.d. bootstrap over
days, so it does not model serial dependence explicitly, and it scores ES only — VaR
coverage at 97.5% is scored separately with Kupiec.

The result separates the models: the Normal ES is **rejected** (Z2 = 0.63, p = 0.008 —
realised tail losses are 63% larger relative to forecast than a correct ES would imply),
Historical sits on the boundary (p = 0.055), and GARCH-EVT is not rejected (p = 0.109).
The 97.5% VaR coverage passes for all three (3.0%, 3.0%, 2.85% versus 2.50%).

All numbers in this section come from `results/backtest_summary.csv` and
`results/tail_summary.csv`.

**GPD threshold sensitivity** (in-sample diagnostic, last window). The shape parameter is
stable around zero, which keeps the tail close to exponential and the ES finite:

| Threshold | u | ξ | β | Exceedances |
|---|---|---|---|---|
| 85th | 0.867 | +0.102 | 0.625 | 75 |
| 90th | 1.077 | −0.067 | 0.841 | 50 |
| 95th | 1.621 | −0.063 | 0.811 | 25 |

![VaR backtest](results/var_backtest.png)

---

## 4. Risk attribution (latest 500 days, zero-mean Normal)

Marginal VaR `∂VaR/∂w_i = (Σw)_i / σ_p · z`, component VaR `CVaR_i = w_i · MVaR_i`.
Euler reconciliation holds by construction: `Σ CVaR_i = 2.488% = total VaR`
(asserted to `1e-6` in code), i.e. **$2.49m** on the $100m book.

| Asset | Capital weight | Standalone vol | Marginal VaR | Component VaR | Risk share | Risk share − weight |
|---|---|---|---|---|---|---|
| WTI Crude Oil | 20.0% | 2.946% | 3.888% | 0.778% | 31.25% | +11.25 pp |
| Henry Hub Gas | 15.0% | 4.952% | 8.521% | 1.278% | 51.38% | +36.38 pp |
| Copper | 15.0% | 2.130% | 1.592% | 0.239% | 9.60% | −5.40 pp |
| Gold | 15.0% | 1.592% | 1.226% | 0.184% | 7.40% | −7.61 pp |
| AUD/USD | 15.0% | 0.592% | 0.193% | 0.029% | 1.16% | −13.84 pp |
| US 10Y T-Note | 20.0% | 0.306% | −0.098% | −0.020% | −0.79% | −20.79 pp |

Two assets (WTI + Gas) carry **82.6% of the risk on 35% of the capital**. The T-note leg
has a *negative* component VaR: it is a net hedge against the book in this window.

![Component VaR](results/component_var.png)

---

## 5. Crisis stress replay ($100m book)

| Crisis | Window | Days | Worst 1-day loss | Cumulative P&L | Largest loss contributor |
|---|---|---|---|---|---|
| 2020 COVID oil crash | 2020-03-01 → 2020-04-30 | 42 | **$8.75m** | −$2.54m | WTI (−$5.27m) |
| 2022 European gas shock | 2022-02-20 → 2022-08-31 | 138 | **$3.81m** | +$2.99m | Copper (−$3.76m) |
| 2023 SVB rates shock | 2023-03-01 → 2023-03-31 | 23 | **$2.05m** | −$1.91m | Henry Hub Gas (−$3.22m) |

The gas shock window ends *profitable* in aggregate because the copper and gold legs
offset the energy loss; the worst single day is still a loss. In all three windows the
$8.75m COVID day is roughly 3.5× the current 99% VaR ($2.49m).

![Stress tests](results/stress_tests.png)

---

## 6. Model limitations

- **Constant weights, no rebalancing.** The book is held at fixed notional weights across
  the whole sample. A real desk changes positions daily, so both the loss series and the
  attribution are a *static-portfolio approximation*.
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
  the shape is clipped at `ξ = 0.85`, which caps the ES. GARCH parameters are refit every
  20 days (cheap, but stale after regime breaks). The 500-day window (≈2 years) is short
  enough to adapt and long enough to include only 5 independent 99% tail events'
  worth of scale information, which is why the DQ test still fails.
- **The 0.50 clip is a patch, not a fix.** It removes the 2026-01-29 roll jump (§1.1) but
  does not remove the other roll jumps, which are smaller than 50%. The effect on the
  backtest is small (one day, one asset), but the continuous series is still the source.
- **Data artefacts.** Forward-filled holidays, one clipped gas return and two dropped WTI
  rows around the negative-price day. Transaction costs, funding and liquidity are zero by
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
