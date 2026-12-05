"""Figures for the README, the guide and the notebooks.

All figures share one style: a near-white surface, recessive hairline grid,
thin marks, a legend whenever more than one series is drawn and a fixed
colour per entity (an arm or a policy keeps its colour in every figure).
The categorical palette is a validated colour-blind-safe ordering; it is used
in slot order and never cycled.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

__all__ = [
    "PALETTE",
    "GRAYS",
    "set_style",
    "color_for",
    "plot_regret",
    "plot_best_arm_rate",
    "plot_posterior_evolution",
    "plot_belief_bands",
    "plot_runlength_heatmap",
    "plot_equity",
    "plot_weights",
    "plot_snapshot_bands",
    "plot_drawdowns",
    "plot_rolling_sharpe",
    "plot_heatmap",
    "plot_universe",
    "plot_identification",
    "plot_bar",
    "savefig",
]

#: validated categorical palette (light surface), used in slot order
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
GRAYS = {"ink": "#0b0b0b", "secondary": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7"}
SURFACE = "#fcfcfb"
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
BLUES = LinearSegmentedColormap.from_list("bb_blues", SEQUENTIAL)
DIVERGING = LinearSegmentedColormap.from_list("bb_div", ["#1c5cab", "#86b6ef", "#f0efec", "#f0a0a0", "#c62828"])

_BENCH_STYLES = {
    "equal weight": dict(color=GRAYS["secondary"], ls="--"),
    "ew": dict(color=GRAYS["secondary"], ls="--"),
    "oracle": dict(color=GRAYS["ink"], ls=":"),
    "s&p 500": dict(color=GRAYS["muted"], ls="-"),
    "sp500": dict(color=GRAYS["muted"], ls="-"),
}


def set_style() -> None:
    """Apply the shared matplotlib style."""
    matplotlib.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 170,
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": GRAYS["ink"],
            "axes.labelsize": 9.5,
            "axes.labelcolor": GRAYS["secondary"],
            "axes.edgecolor": GRAYS["axis"],
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRAYS["grid"],
            "grid.linewidth": 0.6,
            "xtick.color": GRAYS["muted"],
            "ytick.color": GRAYS["muted"],
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 1.6,
            "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        }
    )


def color_for(name: str, index: int | None = None, kind: str = "entity") -> dict[str, Any]:
    """Line style for a named series.

    Benchmarks (equal weight, oracle, the index) are drawn in neutral grays
    with distinct dashes; everything else takes palette slot ``index`` - the
    position of the series in the figure, which the scripts keep identical
    across figures so that an arm or a policy keeps its colour throughout.
    """
    key = name.lower()
    for bench, style in _BENCH_STYLES.items():
        if key.startswith(bench):
            return dict(style)
    if index is None:
        index = 0
    return {"color": PALETTE[index % len(PALETTE)], "ls": "-"}


def _finish(ax, title: str | None, xlabel: str | None, ylabel: str | None, legend: bool = True) -> None:
    if title:
        ax.set_title(title, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        if len(labels) >= 2:
            ax.legend(loc="best")


def savefig(fig, path, **kw) -> None:
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", **kw)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Simulation figures
# --------------------------------------------------------------------------- #
def plot_regret(
    results: dict[str, Any],
    title: str = "Cumulative pseudo-regret",
    ax=None,
    band: float | None = 0.9,
    change_points: Iterable[int] | None = None,
    xlabel: str = "round",
    ylabel: str = "cumulative regret",
    log_y: bool = False,
):
    """Mean cumulative regret per policy with an optional quantile band."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
    else:
        fig = ax.figure
    for i, (name, res) in enumerate(results.items()):
        st = color_for(name, i, kind="policy")
        x = np.arange(1, res.T + 1)
        m = res.mean_regret()
        ax.plot(x, m, label=name, **st)
        if band:
            lo, hi = res.regret_band(band)
            ax.fill_between(x, lo, hi, color=st["color"], alpha=0.10, linewidth=0)
    if change_points:
        for c in change_points:
            ax.axvline(c, color=GRAYS["axis"], lw=0.8, ls="--", zorder=0)
    if log_y:
        ax.set_yscale("log")
    _finish(ax, title, xlabel, ylabel)
    return fig, ax


def plot_best_arm_rate(results: dict[str, Any], title: str = "Capital on the best arm", ax=None,
                       change_points: Iterable[int] | None = None, smooth: int = 1):
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
    else:
        fig = ax.figure
    for i, (name, res) in enumerate(results.items()):
        st = color_for(name, i, kind="policy")
        y = res.best_arm_rate()
        if smooth > 1:
            y = pd.Series(y).rolling(smooth, min_periods=1).mean().to_numpy()
        ax.plot(np.arange(1, res.T + 1), y, label=name, **st)
    if change_points:
        for c in change_points:
            ax.axvline(c, color=GRAYS["axis"], lw=0.8, ls="--", zorder=0)
    ax.set_ylim(0, 1.02)
    _finish(ax, title, "round", "share of capital / pulls")
    return fig, ax


def plot_posterior_evolution(
    param_history: Sequence[np.ndarray],
    rounds: Sequence[int],
    true_means: np.ndarray,
    arm_names: Sequence[str] | None = None,
    title: str = "How the posteriors sharpen",
    xlim: tuple[float, float] | None = None,
):
    """Small multiples of the marginal posterior density of each arm's mean.

    ``param_history[i]`` is a ``(K, 4)`` array of NIG parameters
    ``(m, kappa, alpha, beta)`` after ``rounds[i]`` rounds.
    """
    from scipy import stats as sps

    K = param_history[0].shape[0]
    arm_names = arm_names or [f"arm {k}" for k in range(K)]
    n = len(rounds)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n + 1, 3.0), sharey=False)
    axes = np.atleast_1d(axes)
    if xlim is None:
        lo = min(p[:, 0].min() - 3 * np.sqrt(p[:, 3] / (p[:, 2] * p[:, 1])).max() for p in param_history[:1])
        hi = max(p[:, 0].max() + 3 * np.sqrt(p[:, 3] / (p[:, 2] * p[:, 1])).max() for p in param_history[:1])
        xlim = (min(lo, true_means.min()), max(hi, true_means.max()))
    xs = np.linspace(xlim[0], xlim[1], 400)
    for ax, params, r in zip(axes, param_history, rounds):
        for k in range(K):
            m, kappa, alpha, beta = params[k]
            dens = sps.t.pdf(xs, df=2 * alpha, loc=m, scale=np.sqrt(beta / (alpha * kappa)))
            ax.plot(xs, dens, color=PALETTE[k], label=arm_names[k], lw=1.4)
            ax.fill_between(xs, dens, color=PALETTE[k], alpha=0.12, lw=0)
            ax.axvline(true_means[k], color=PALETTE[k], lw=0.9, ls=":", alpha=0.9)
        ax.set_title(f"after {r} rounds", loc="left", fontsize=10)
        ax.set_yticks([])
        ax.set_xlim(*xlim)
        ax.grid(False)
    axes[0].set_ylabel("posterior density of the mean")
    axes[-1].legend(loc="upper left", fontsize=8)   # the last panel has the most empty space
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    return fig, axes


def plot_belief_bands(trace: dict[str, Any], arm_names: Sequence[str] | None = None,
                      title: str = "Posterior mean and 90% credible band vs truth", ax=None,
                      change_points: Iterable[int] | None = None):
    """Posterior mean with credible band per arm, dotted true means underneath."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
    else:
        fig = ax.figure
    snaps = trace["snapshots"]
    t = trace["snapshot_rounds"]
    K = snaps[0]["mean"].size
    arm_names = arm_names or [f"arm {k}" for k in range(K)]
    means = np.vstack([s["mean"] for s in snaps])
    lower = np.vstack([s["lower"] for s in snaps])
    upper = np.vstack([s["upper"] for s in snaps])
    truth = trace["true_means"]
    for k in range(K):
        ax.plot(t, means[:, k], color=PALETTE[k], label=arm_names[k])
        ax.fill_between(t, lower[:, k], upper[:, k], color=PALETTE[k], alpha=0.12, lw=0)
        ax.plot(np.arange(1, truth.shape[0] + 1), truth[:, k], color=PALETTE[k], ls=":", lw=1.0)
    if change_points:
        for c in change_points:
            ax.axvline(c, color=GRAYS["axis"], lw=0.8, ls="--", zorder=0)
    _finish(ax, title, "round", "mean reward")
    return fig, ax


def plot_runlength_heatmap(run_length_probs: np.ndarray, rewards: np.ndarray,
                           change_points: Iterable[int] | None = None,
                           title: str = "Bayesian online change-point detection"):
    """Top: the observed rewards; bottom: the run-length posterior over time."""
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True, layout="constrained",
                                   gridspec_kw={"height_ratios": [1, 2.2]})
    T = rewards.size
    ax0.plot(np.arange(1, T + 1), rewards, color=PALETTE[0], lw=0.8)
    ax0.set_ylabel("reward")
    ax0.set_title(title, loc="left")
    P = run_length_probs.T  # (R+1, T)
    ax1.imshow(np.log10(P + 1e-6), aspect="auto", origin="lower", cmap=BLUES,
               extent=(0.5, T + 0.5, -0.5, P.shape[0] - 0.5), vmin=-4, vmax=0)
    ax1.set_ylabel("run length (rounds since change)")
    ax1.set_xlabel("round")
    ax1.grid(False)
    if change_points:
        for c in change_points:
            ax0.axvline(c, color=GRAYS["ink"], lw=0.8, ls="--")
            ax1.axvline(c, color="#ffffff", lw=0.8, ls="--")
    return fig, (ax0, ax1)


def plot_identification(curves: dict[str, np.ndarray], title: str = "Probability of backing the best arm",
                        xlabel: str = "rounds (trading days)", ax=None, hlines: Sequence[float] = (0.5, 0.9)):
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
    else:
        fig = ax.figure
    for i, (name, y) in enumerate(curves.items()):
        ax.plot(np.arange(1, y.size + 1), y, label=name, color=PALETTE[i])
    for h in hlines:
        ax.axhline(h, color=GRAYS["axis"], lw=0.8, ls=":")
    ax.set_ylim(0, 1.02)
    _finish(ax, title, xlabel, "share of capital on the best arm")
    return fig, ax


# --------------------------------------------------------------------------- #
# Backtest figures
# --------------------------------------------------------------------------- #
def plot_equity(returns: pd.DataFrame, title: str = "Growth of 1 unit", log: bool = True, ax=None,
                kind: str = "policy", label_ends: bool = True, ylabel: str | None = None):
    """Cumulative wealth of every column."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
    else:
        fig = ax.figure
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    for i, col in enumerate(wealth.columns):
        st = color_for(str(col), i, kind=kind)
        ax.plot(wealth.index, wealth[col], label=str(col), **st)
        if label_ends:
            ax.annotate(f" {wealth[col].iloc[-1]:.1f}x", (wealth.index[-1], wealth[col].iloc[-1]),
                        fontsize=7.5, color=st["color"], va="center")
    if log:
        ax.set_yscale("log")
    _finish(ax, title, None, ylabel or ("wealth (log scale)" if log else "wealth"))
    return fig, ax


def plot_weights(weights: pd.DataFrame, title: str = "Allocation over time", freq: str | None = "ME", ax=None):
    """Stacked area of the capital allocation across arms."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.6, 3.6))
    else:
        fig = ax.figure
    w = weights.resample(freq).mean() if freq else weights
    w = w.clip(lower=0)
    ax.stackplot(w.index, [w[c].to_numpy() for c in w.columns], labels=[str(c) for c in w.columns],
                 colors=PALETTE[: w.shape[1]], alpha=0.9, lw=0)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    _finish(ax, title, None, "share of capital", legend=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=min(6, w.shape[1]), fontsize=8)
    return fig, ax


def plot_snapshot_bands(run, title: str = "Posterior mean of each arm's reward (90% band)", ax=None,
                        scale: float = 1.0, ylabel: str = "posterior mean reward per period"):
    """Posterior means and credible bands from a BanditRun's snapshots."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.6, 4.0))
    else:
        fig = ax.figure
    mean = run.snapshot_frame("mean") * scale
    lower = run.snapshot_frame("lower") * scale
    upper = run.snapshot_frame("upper") * scale
    for i, col in enumerate(mean.columns):
        ax.plot(mean.index, mean[col], color=PALETTE[i], label=str(col), lw=1.3)
        ax.fill_between(mean.index, lower[col], upper[col], color=PALETTE[i], alpha=0.10, lw=0)
    ax.axhline(0, color=GRAYS["axis"], lw=0.8)
    # the first few periods have enormous bands (almost no data); do not let them set the scale
    skip = min(len(mean) // 10, 52)
    if len(mean) > skip + 10:
        lo = float(np.nanquantile(lower.iloc[skip:].to_numpy(), 0.01))
        hi = float(np.nanquantile(upper.iloc[skip:].to_numpy(), 0.99))
        pad = 0.1 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
    _finish(ax, title, None, ylabel)
    return fig, ax


def plot_drawdowns(returns: pd.DataFrame, title: str = "Drawdowns", ax=None, kind: str = "policy"):
    from .backtest.metrics import drawdown_series

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.6, 3.2))
    else:
        fig = ax.figure
    dd = drawdown_series(returns)
    for i, col in enumerate(dd.columns):
        st = color_for(str(col), i, kind=kind)
        ax.plot(dd.index, dd[col], label=str(col), lw=1.1, **st)
    ax.set_ylim(min(dd.min().min() * 1.05, -0.05), 0.01)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _finish(ax, title, None, "drawdown")
    return fig, ax


def plot_rolling_sharpe(returns: pd.DataFrame, window: int = 252, title: str = "Rolling 1-year Sharpe ratio",
                        ax=None, kind: str = "policy"):
    from .backtest.metrics import rolling_sharpe

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.6, 3.4))
    else:
        fig = ax.figure
    rs = rolling_sharpe(returns, window)
    for i, col in enumerate(rs.columns):
        st = color_for(str(col), i, kind=kind)
        ax.plot(rs.index, rs[col], label=str(col), lw=1.1, **st)
    ax.axhline(0, color=GRAYS["axis"], lw=0.8)
    _finish(ax, title, None, "Sharpe (trailing 252 days)")
    return fig, ax


def plot_heatmap(table: pd.DataFrame, title: str = "", fmt: str = "{:.2f}", cmap=None, ax=None,
                 xlabel: str | None = None, ylabel: str | None = None, center: float | None = None,
                 cbar_label: str | None = None):
    """Annotated heatmap of a small table (sequential blue by default)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(1.0 + 0.95 * table.shape[1], 0.9 + 0.55 * table.shape[0]))
    else:
        fig = ax.figure
    vals = table.to_numpy(dtype=float)
    if center is None:
        cmap = cmap or BLUES
        im = ax.imshow(vals, cmap=cmap, aspect="auto")
    else:
        cmap = cmap or DIVERGING
        span = np.nanmax(np.abs(vals - center))
        im = ax.imshow(vals, cmap=cmap, aspect="auto", vmin=center - span, vmax=center + span)
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels([str(c) for c in table.columns], rotation=0)
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels([str(i) for i in table.index])
    ax.grid(False)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isnan(v):
                continue
            if center is None:
                strength = (v - np.nanmin(vals)) / (np.nanmax(vals) - np.nanmin(vals) + 1e-12)
            else:
                strength = abs(v - center) / (span + 1e-12)
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="#ffffff" if strength > 0.6 else GRAYS["ink"])
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.outline.set_visible(False)
    if cbar_label:
        cb.set_label(cbar_label)
    _finish(ax, title, xlabel, ylabel, legend=False)
    return fig, ax


def plot_universe(prices: pd.DataFrame, index: pd.Series | None = None, title: str = "The investable universe"):
    """Normalised prices of every asset (thin gray) plus the equal-weight basket."""
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    norm = prices / prices.iloc[0]
    for col in norm.columns:
        ax.plot(norm.index, norm[col], color=GRAYS["axis"], lw=0.6, alpha=0.8)
    basket = (1.0 + prices.pct_change().fillna(0.0).mean(axis=1)).cumprod()
    ax.plot(basket.index, basket, color=PALETTE[0], lw=1.8, label="equal-weight basket (daily rebalanced)")
    if index is not None:
        idx = index.reindex(prices.index).ffill()
        ax.plot(idx.index, idx / idx.iloc[0], color=PALETTE[1], lw=1.5, label=str(index.name))
    ax.plot([], [], color=GRAYS["axis"], lw=0.8, label="individual stocks")
    ax.set_yscale("log")
    _finish(ax, title, None, "growth of 1 unit (log scale)")
    return fig, ax


def plot_bar(values: pd.Series, title: str = "", ylabel: str = "", ax=None, kind: str = "policy",
             fmt: str = "{:.2f}", highlight: str | None = None):
    """Horizontal bars for a one-dimensional comparison (e.g. Sharpe per policy)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.8, 0.5 + 0.42 * len(values)))
    else:
        fig = ax.figure
    names = [str(i) for i in values.index]
    colors = [color_for(n, i, kind=kind)["color"] for i, n in enumerate(names)]
    y = np.arange(len(values))[::-1]
    ax.barh(y, values.to_numpy(), color=colors, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    for yi, v in zip(y, values.to_numpy()):
        ax.text(v + (0.01 * np.nanmax(np.abs(values.to_numpy()))), yi, fmt.format(v), va="center", fontsize=8,
                color=GRAYS["secondary"])
    ax.axvline(0, color=GRAYS["axis"], lw=0.8)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    _finish(ax, title, ylabel, None, legend=False)
    return fig, ax
