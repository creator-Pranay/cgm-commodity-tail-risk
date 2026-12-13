"""Rolling, strictly out-of-sample 1-day VaR (99%) and ES (97.5%) forecasts.

Window      : 500 trading days, history up to t-1 only.
Models      : (A) parametric Normal, (B) historical simulation,
              (C) GARCH(1,1) conditional volatility + GPD tail on standardized losses.

The GARCH parameters are re-estimated every 20 trading days for runtime; between
refits the conditional variance is filtered forward one observation at a time
with the observed loss, so no future information enters the forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import genpareto, norm

WINDOW = 500
REFIT_EVERY = 20
XI_BOUNDS = (-0.4, 0.85)  # keeps the GPD ES finite


# --------------------------------------------------------------------------- A
def rolling_normal(loss: pd.Series, p_var: float = 0.99, p_es: float = 0.975) -> pd.DataFrame:
    """Parametric Normal VaR/ES.  Mean and sd are the rolling sample moments."""
    mu = loss.rolling(WINDOW).mean().shift(1)
    sd = loss.rolling(WINDOW).std(ddof=1).shift(1)
    z = norm.ppf(p_var)
    var = mu + z * sd
    var_es = mu + norm.ppf(p_es) * sd            # 97.5% quantile, needed to score ES
    es = mu + sd * norm.pdf(norm.ppf(p_es)) / (1.0 - p_es)
    out = pd.DataFrame({"VaR": var, "VaR975": var_es, "ES": es}).dropna()
    return out


# --------------------------------------------------------------------------- B
def rolling_historical(loss: pd.Series, p_var: float = 0.99, p_es: float = 0.975) -> pd.DataFrame:
    """Historical simulation: empirical VaR quantile, mean of tail losses for ES."""
    rows = {}
    vals = loss.to_numpy()
    idx = loss.index
    for i in range(WINDOW, len(vals)):
        win = vals[i - WINDOW:i]
        q_es = np.quantile(win, p_es)
        rows[idx[i]] = (np.quantile(win, p_var), q_es, win[win >= q_es].mean())
    out = pd.DataFrame.from_dict(rows, orient="index", columns=["VaR", "VaR975", "ES"])
    return out


# --------------------------------------------------------------------------- C
def _fit_garch(loss_window: pd.Series):
    """Zero-mean GARCH(1,1) on loss*100 (numerical stability)."""
    model = arch_model(loss_window.to_numpy() * 100.0, mean="Zero", vol="GARCH", p=1, q=1, rescale=False)
    return model.fit(disp="off", show_warning=False)


def _gpd_tail(z: np.ndarray, p_var: float, p_es: float, alpha_u: float):
    """Fit a GPD to standardized-loss exceedances and return (u, xi, beta)."""
    u = float(np.quantile(z, alpha_u))
    exc = z[z > u] - u
    if len(exc) < 20:
        return None
    xi, _, beta = genpareto.fit(exc, floc=0)
    xi = float(np.clip(xi, *XI_BOUNDS))
    return u, xi, float(beta)


def _tail_quantile(u: float, xi: float, beta: float, n: int, n_u: int, p: float) -> float:
    """Quantile of the standardized loss distribution implied by the GPD tail."""
    ratio = n * (1.0 - p) / n_u
    if abs(xi) < 1e-6:
        return u + beta * np.log(1.0 / ratio)
    return u + beta / xi * (ratio ** (-xi) - 1.0)


def rolling_garch_evt(loss: pd.Series, p_var: float = 0.99, p_es: float = 0.975,
                      alpha_u: float = 0.90, refit_every: int = REFIT_EVERY) -> pd.DataFrame:
    """GARCH(1,1) volatility scaled GPD tail quantiles, 1-day ahead."""
    vals = loss.to_numpy()
    idx = loss.index
    rows = {}
    state = None  # (omega, alpha, beta, sigma2_last, last_loss_scaled)
    tail = None   # (u, xi, beta, n, n_u)

    for i in range(WINDOW, len(vals)):
        need_fit = state is None or (i - WINDOW) % refit_every == 0
        if need_fit:
            res = _fit_garch(loss.iloc[i - WINDOW:i])
            omega, alpha, beta = (float(v) for v in res.params[["omega", "alpha[1]", "beta[1]"]])
            cv = np.asarray(res.conditional_volatility, dtype=float)
            resid = np.asarray(res.resid, dtype=float)
            sig2_last = float(cv[-1]) ** 2
            last_l = float(vals[i - 1] * 100.0)
            state = (omega, alpha, beta, sig2_last, last_l)

            z = (resid / cv)[~np.isnan(resid / cv)]
            fitted = _gpd_tail(z, p_var, p_es, alpha_u)
            if fitted is not None:
                tu, txi, tbeta = fitted
                tail = (tu, txi, tbeta, len(z), int((z > tu).sum()))

        if tail is None:
            continue

        omega, alpha, beta, sig2_last, last_l = state
        sig2_next = omega + alpha * last_l ** 2 + beta * sig2_last
        sigma_next = np.sqrt(max(sig2_next, 1e-12)) / 100.0

        u, xi, beta_gpd, n, n_u = tail
        q_var = _tail_quantile(u, xi, beta_gpd, n, n_u, p_var)
        q_es = _tail_quantile(u, xi, beta_gpd, n, n_u, p_es)
        es_tail = (q_es + beta_gpd - xi * u) / (1.0 - xi)

        # q_es is the 97.5% quantile of the standardised loss, so it is the
        # 97.5% VaR forecast; es_tail is the tail mean above it.
        rows[idx[i]] = (sigma_next * q_var, sigma_next * q_es, sigma_next * es_tail)

        # advance the filter with the realised loss of day i (information at t)
        state = (omega, alpha, beta, sig2_next, float(vals[i] * 100.0))

    return pd.DataFrame.from_dict(rows, orient="index", columns=["VaR", "VaR975", "ES"])


def threshold_sensitivity(loss: pd.Series, alphas=(0.85, 0.90, 0.95)) -> pd.DataFrame:
    """Diagnostic only (in-sample on the last window): GPD shape across thresholds."""
    res = _fit_garch(loss.iloc[-WINDOW:])
    resid = np.asarray(res.resid, dtype=float)
    zz = resid / np.asarray(res.conditional_volatility, dtype=float)
    z = zz[~np.isnan(zz)]
    out = []
    for a in alphas:
        t = _gpd_tail(z, 0.99, 0.975, a)
        if t is None:
            out.append({"threshold_pct": int(a * 100), "u": np.nan, "xi": np.nan,
                        "beta": np.nan, "n_exceed": 0})
            continue
        u, xi, beta = t
        out.append({"threshold_pct": int(a * 100), "u": float(u), "xi": xi,
                    "beta": beta, "n_exceed": int((z > u).sum())})
    return pd.DataFrame(out)
