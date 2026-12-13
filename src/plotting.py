"""Three publication-quality charts written to results/."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .attribution import CRISES

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25,
})


def plot_var_backtest(loss: pd.Series, normal: pd.DataFrame, garch: pd.DataFrame, path: str):
    idx = garch.index
    l = loss.reindex(idx) * 100
    n = normal["VaR"].reindex(idx) * 100
    g = garch["VaR"] * 100
    breach = l > g

    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(idx, l, color="#333333", lw=0.55, label="Daily portfolio loss (%)")
    ax.plot(idx, n, color="#1f77b4", lw=0.9, label="Normal 99% VaR")
    ax.plot(idx, g, color="#d62728", lw=0.9, label="GARCH-EVT 99% VaR")
    ax.scatter(idx[breach], l[breach], s=14, color="#d62728", zorder=5,
               label=f"GARCH-EVT breaches (n={int(breach.sum())})")
    ax.set_title("Out-of-sample 1-day portfolio loss vs. 99% VaR forecasts")
    ax.set_ylabel("Loss (% of notional)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False,
              ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_component_var(cv: pd.DataFrame, path: str):
    y = np.arange(len(cv))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.barh(y - 0.2, cv["Capital weight %"], height=0.38, color="#9ecae1", label="Capital weight %")
    ax.barh(y + 0.2, cv["Risk share %"], height=0.38, color="#08519c", label="Component VaR risk share %")
    ax.set_yticks(y)
    ax.set_yticklabels(cv["Asset"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Percent")
    ax.set_title("Euler risk decomposition: capital weight vs. risk contribution (latest 500d)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_stress(st: pd.DataFrame, path: str):
    y = np.arange(len(st))
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.barh(y, st["Worst 1-day loss $m"], color="#a63603")
    for yi, v in zip(y, st["Worst 1-day loss $m"]):
        ax.text(v, yi, f"  {v:,.1f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(st["Crisis"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Worst 1-day loss, USD m (100m book)")
    ax.set_title("Historical stress replay: worst single-day loss per crisis window")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
