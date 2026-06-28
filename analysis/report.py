"""
analysis/report.py

Takes backtest results and produces:
1. Summary statistics table (mean IC, ICIR, annualized L/S return, Sharpe)
2. Cumulative quintile return chart
3. IC over time chart
4. IC decay chart

All charts use matplotlib and are returned as Figure objects
so they can be displayed in a notebook or saved to disk.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ------------------------------------------------------------------
# Summary statistics
# ------------------------------------------------------------------

def compute_summary(results: dict, factor_name: str) -> pd.DataFrame:
    """
    Compute summary statistics from backtest results.

    Returns a single-row DataFrame with columns:
        Factor, Mean IC, IC Std, ICIR, Ann. L/S Return, L/S Sharpe, Win Rate
    """
    ic = results["ic_series"].dropna()
    ls = results["long_short_returns"].dropna()

    mean_ic   = ic.mean()
    ic_std    = ic.std()
    icir      = mean_ic / ic_std if ic_std > 0 else np.nan

    # Annualized long-short return (compounded, monthly → annual)
    ann_ls    = (1 + ls).prod() ** (12 / len(ls)) - 1

    # Sharpe of long-short (monthly, annualized, no risk-free rate adjustment)
    ls_sharpe = ls.mean() / ls.std() * np.sqrt(12) if ls.std() > 0 else np.nan

    # Win rate: fraction of months where L/S > 0
    win_rate  = (ls > 0).mean()

    summary = pd.DataFrame([{
        "Factor":           factor_name,
        "Mean IC":          round(mean_ic, 4),
        "IC Std":           round(ic_std, 4),
        "ICIR":             round(icir, 3),
        "Ann. L/S Return":  f"{ann_ls:.1%}",
        "L/S Sharpe":       round(ls_sharpe, 3),
        "Win Rate":         f"{win_rate:.1%}",
        "N Months":         len(ic),
    }])
    return summary


# ------------------------------------------------------------------
# Chart 1: Cumulative quintile returns
# ------------------------------------------------------------------

def plot_quintile_returns(results: dict, factor_name: str) -> plt.Figure:
    """
    Cumulative return of each quintile portfolio over time.

    The key visual: if the factor works, one should see Q5 on top
    and Q1 on the bottom, with a roughly monotone ordering in between.
    """
    qr = results["quantile_returns"].dropna(how="all")
    labels = results["quantile_labels"]

    # Cumulative product: (1+r1)*(1+r2)*... - 1
    cumulative = (1 + qr).cumprod() - 1

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(labels)))
    for label, color in zip(labels, colors):
        ax.plot(cumulative.index, cumulative[label] * 100,
                label=label, color=color, linewidth=1.8)

    # Also plot L/S
    ls_cum = (1 + results["long_short_returns"].dropna()).cumprod() - 1
    ax.plot(ls_cum.index, ls_cum * 100,
            label="L/S (Q5-Q1)", color="black",
            linewidth=2, linestyle="--")

    ax.set_title(f"{factor_name}: Cumulative Quintile Returns", fontsize=14)
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_xlabel("")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# Chart 2: IC over time
# ------------------------------------------------------------------

def plot_ic_series(results: dict, factor_name: str) -> plt.Figure:
    """
    Monthly IC values over time, with a rolling 12-month average.

    We want to see a stable positive IC.
    Large swings suggest the factor is regime-dependent.
    """
    ic = results["ic_series"].dropna()
    rolling_ic = ic.rolling(12).mean()

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.bar(ic.index, ic.values, color=["#2ecc71" if v > 0 else "#e74c3c" for v in ic],
           alpha=0.5, width=20, label="Monthly IC")
    ax.plot(rolling_ic.index, rolling_ic.values,
            color="black", linewidth=2, label="12M Rolling Mean IC")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axhline(ic.mean(), color="blue", linewidth=1,
               linestyle=":", label=f"Mean IC = {ic.mean():.4f}")

    ax.set_title(f"{factor_name}: IC Over Time", fontsize=14)
    ax.set_ylabel("Information Coefficient")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# Chart 3: IC decay
# ------------------------------------------------------------------

def plot_ic_decay(ic_decay: pd.Series, factor_name: str) -> plt.Figure:
    """
    Mean IC at each forward lag (1 to N months).

    Shows how quickly the factor signal fades.
    Momentum: slow decay. Reversal: sharp drop after lag 1.
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(ic_decay.index, ic_decay.values,
           color="#3498db", alpha=0.8, edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_title(f"{factor_name}: IC Decay by Forward Lag", fontsize=14)
    ax.set_xlabel("Forward Lag (months)")
    ax.set_ylabel("Mean IC")
    ax.set_xticks(ic_decay.index)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------
# Convenience: run full report
# ------------------------------------------------------------------

def full_report(
    results: dict,
    ic_decay: pd.Series,
    factor_name: str,
    save_dir: str = None,
):
    """
    Print summary table and display (or save) all three charts.

    Parameters
    ----------
    save_dir : str or None
        If provided, saves figures as PNG files in that directory.
        If None, calls plt.show() (works in Jupyter).
    """
    summary = compute_summary(results, factor_name)
    print("\n=== Factor Summary ===")
    print(summary.to_string(index=False))
    print()

    fig1 = plot_quintile_returns(results, factor_name)
    fig2 = plot_ic_series(results, factor_name)
    fig3 = plot_ic_decay(ic_decay, factor_name)

    if save_dir:
        import os
        os.makedirs(save_dir, exist_ok=True)
        fig1.savefig(os.path.join(save_dir, f"{factor_name}_quintile_returns.png"), dpi=150)
        fig2.savefig(os.path.join(save_dir, f"{factor_name}_ic_series.png"), dpi=150)
        fig3.savefig(os.path.join(save_dir, f"{factor_name}_ic_decay.png"), dpi=150)
        print(f"Charts saved to {save_dir}")
    else:
        plt.show()

    return summary
