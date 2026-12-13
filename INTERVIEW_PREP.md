# Interview prep — CGM tail-risk engine

Short study sheet. Every number refers to what `run_pipeline.py` actually printed.

---

## Part 1 — Five whiteboard derivations

### 1. Parametric Normal VaR and ES

Loss `L ~ N(μ, σ²)`. VaR at level `p`:

```
P(L > VaR) = 1 - p
VaR = μ + σ Φ⁻¹(p)
```

ES is the mean loss *beyond* VaR:

```
ES = E[L | L > VaR] = μ + σ · φ(z_p) / (1 - p),   z_p = Φ⁻¹(p)
```

Derivation of the second term: for `X ~ N(0,1)`, `E[X | X > z] = φ(z)/(1-Φ(z))`. Set
`z = Φ⁻¹(p)`, so `1-Φ(z) = 1-p`. At `p = 0.975`: `z = 1.9600`, `φ(z) = 0.05844`,
so `ES = μ + 2.338 σ` versus `VaR(0.99) = μ + 2.326 σ`. ES at 97.5% is only slightly
above VaR at 99% under Normality — that is exactly the property that breaks in fat tails.

### 2. GARCH(1,1) recursion and the 1-step forecast

```
σ²_t = ω + α ε²_{t-1} + β σ²_{t-1},   ε_t = σ_t z_t,  z_t ~ iid(0,1)
```

Because `E[ε²_t | F_{t-1}] = σ²_t`, the one-step forecast is just the recursion evaluated
at known quantities:

```
σ̂²_{t+1} = ω + α L²_t + β σ̂²_t
```

Stationarity needs `α + β < 1`; then the unconditional variance is `ω/(1-α-β)` and the
half-life of a shock is `ln(0.5)/ln(α+β)`. I fit with `mean="Zero"` (a mean equation
would add noise; the loss mean is small relative to its volatility) and scale by 100 for
numerical stability.

### 3. GPD tail quantile

Pickands–Balkema–de Haan: for a high threshold `u`, excesses `y = z - u` converge to a
Generalized Pareto distribution.

```
S(y) = P(z > u + y) = (N_u / n) · (1 + ξ y / β)^(-1/ξ)
```

Set `S(y) = 1 - p` and invert:

```
y_p = (β/ξ) · [ (n(1-p)/N_u)^(-ξ) - 1 ]
VaR_p = σ̂_{t+1} · (u + y_p)                     # multiply back into loss units
ES_p  = σ̂_{t+1} · [ (u + y_ES) + (β - ξ u) ] / (1 - ξ)
```

The `(1-ξ)` denominator is why `ξ < 1` is required for a finite ES, and why I clip
`ξ ≤ 0.85`. When `ξ → 0` the bracket becomes `β ln(N_u/(n(1-p)))`; I use that limit in
code to avoid a 0/0.

### 4. Kupiec proportion-of-failures LR test

`x` breaches in `n` days, null `p₀ = 0.01`. Under H₀, `x ~ Bin(n, p₀)`.

```
LR = -2 ln [ (1-p₀)^(n-x) p₀^x / (1-p̂)^(n-x) p̂^x ],   p̂ = x/n
```

`LR ~ χ²(1)`. In the project: Normal gets `x = 38`, `LR = 16.41`, p = 0.0001 → reject.
Historical and GARCH-EVT get `x = 24`, `LR = 1.65`, p = 0.199 → fail to reject. Note the
test is two-sided in spirit: too *few* breaches also means the model is mis-calibrated
(over-conservative capital), it just does not reject.

### 5. Engle–Manganelli Dynamic Quantile (DQ) OLS test

Define the hit `I_t = 1{L_t > VaR_t}` and the centered hit `H_t = I_t - p`. Run OLS:

```
H_t = β₀ + β₁H_{t-1} + … + β₄H_{t-4} + β₅ VaR_t + u_t
```

All coefficients should be zero if the VaR is correctly specified (correct coverage,
no clustering, no dependence on the VaR level). Wald statistic:

```
DQ = β̂' (X'X) β̂ / (p(1-p))  ~  χ²(k),  k = 6
```

I use the finite-sample form with the `X'X` matrix and compare to `χ²(6)`; a heteroskedastic
version would divide by `X'X` scaled by the residual variance instead. In the project:
Normal 235.05 (p ≈ 0), Historical 99.86 (p ≈ 0), GARCH-EVT 16.36 (p = 0.012).

---

## Part 2 — Five "how does this break?"

**1. "Your weights never change."**
Yes — static $100m book, no rebalancing, no P&L compounding. A real book drifts and is
re-hedged intraday. Impact: the loss series and both the VaR level and the component VaR
are a *buy-and-hold approximation*. What I would add: daily position file, P&L
attribution at trade level, and a clean/ dirty-P&L split.

**2. "Univariate GARCH on the portfolio ignores correlation."**
Correct. GARCH sees only the aggregate loss, so it cannot tell whether a big move came
from one asset or from correlated moves. It also cannot produce asset-level GARCH VaR, so
the attribution table is Normal-based. What I would add: DCC-GARCH or a t-copula, plus a
multivariate stress that shocks correlations, not just levels.

**3. "You test VaR but not ES."**
Correct, and it is the weakest link, because 97.5% ES is the actual regulatory object.
Exceedance counts (38 / 23 / 23 vs 2.5% target) are descriptive only. What I would add:
Acerbi–Székely ES backtests, a joint loss-function test, and a score-based comparison so
the models are ranked on ES, not only on VaR hits.

**4. "GARCH-EVT still fails DQ."**
It does (p = 0.012). Two reasons: the 500-day window is short relative to how rarely a
99% tail is sampled, and refitting only every 20 days leaves the parameters stale through
a regime break. What I would add: GAS/realized-vol dynamics, or a longer window with a
Student-t innovation so the extreme tail is not left entirely to the GPD.

**5. "Your data are proxies."**
Continuous front-month adjusted futures have roll artefacts (the clipped 2026-01-29 gas
return is one), no roll yield, and no bid-ask. WTI going negative on 2020-04-20 forced two
dropped rows — a real engine would handle negative prices explicitly (e.g. price-level or
P&L-based returns, or a shifted-log transform). Futures are margined, so a "loss" is P&L
on notional, not capital at risk the way an equity position is.

---

## Numbers to remember

| | Normal | Historical | GARCH-EVT |
|---|---|---|---|
| Breaches / 1,827 days | 38 (2.08%) | 24 (1.31%) | 24 (1.31%) |
| Kupiec p | 0.0001 | 0.199 | 0.199 |
| DQ p | 0.000 | 0.000 | 0.012 |
| Mean 97.5% ES | 2.45% | 3.02% | 2.78% |

- Total 99% VaR (latest 500d): **2.488% ≈ $2.49m** on $100m.
- Gas + WTI = **82.6% of risk on 35% of capital**; T-note component VaR is negative.
- Worst stress day: **$8.75m**, COVID, 2020-03 → 2020-04.
- GPD `ξ` between −0.07 and +0.10 across 85/90/95th-percentile thresholds.
