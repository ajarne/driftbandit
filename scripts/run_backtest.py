#!/usr/bin/env python3
"""Real-data backtest: Bayesian bandits allocating across six strategy arms.

    python scripts/run_backtest.py                 # bundled 1990-2022 data, ~4 min
    python scripts/run_backtest.py --data my.csv   # any dates x tickers price file
    python scripts/run_backtest.py --quick         # fewer seeds / smaller grids

Writes figures to ``reports/figures`` and tables to ``reports/tables``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from driftbandit import plotting as viz  # noqa: E402
from driftbandit.backtest import (  # noqa: E402
    bootstrap_sharpe,
    bootstrap_sharpe_difference,
    build_arms,
    deflated_sharpe_ratio,
    placebo_test,
    probabilistic_sharpe_ratio,
    realised_regret,
    run_bandit,
    sharpe,
    sharpe_by_period,
    summary,
    walk_forward_select,
)
from driftbandit.data import load_index, load_prices  # noqa: E402
from driftbandit.policies import (  # noqa: E402
    BOCPDThompson,
    EqualWeight,
    Exp3,
    FixedArm,
    FollowTheLeader,
    Hedge,
    NIGThompson,
    NIWThompson,
    PlugInMeanVariance,
)
from driftbandit.posteriors import NIGPrior, NIWPrior  # noqa: E402
from driftbandit.strategies import default_arms  # noqa: E402

FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
PERIODS_PER_YEAR = 252


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    """Tiny GitHub-flavoured markdown table writer (no tabulate dependency)."""
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, name: str, floatfmt: str = "{:.2f}") -> None:
    df.to_csv(TAB / f"{name}.csv")
    (TAB / f"{name}.md").write_text(to_markdown(df, floatfmt))


RISK_AVERSION = 5.0  # per-period units: with ~1.4% weekly vol the variance penalty is ~0.1%/week, the size of a good arm's mean


def make_policies(K: int, prior: NIGPrior, memory: int, best_arm: int, best_name: str, scale: float):
    """Policy factories keyed by display name.  Stochastic ones take a seed.

    Three families: the Bayesian bandits (independent NIG posteriors, the
    joint NIW posterior and its predictive mean-variance variant), the
    online-learning baselines (Hedge, EXP3) and the practitioner / classical
    baselines (follow-the-leader, plug-in mean-variance, equal weight, oracle).
    """
    niw = NIWPrior.from_scale(K, scale)
    gamma = 1.0 - 1.0 / memory
    return {
        "TS-NIG (no forgetting)": lambda s: NIGThompson(K, prior, utility="sharpe", n_samples=1000, seed=s),
        f"TS-NIG discount ({memory}w memory)": lambda s: NIGThompson(
            K, prior, discount=gamma, utility="sharpe", n_samples=1000, seed=s
        ),
        f"TS-NIG window ({memory}w)": lambda s: NIGThompson(K, prior, window=memory, utility="sharpe", n_samples=1000, seed=s),
        f"TS-BOCPD (hazard 1/{memory})": lambda s: BOCPDThompson(
            K, prior, hazard=1.0 / memory, max_run_length=max(400, 4 * memory), utility="sharpe", n_samples=1000, seed=s
        ),
        "TS-NIW joint posterior (no forgetting)": lambda s: NIWThompson(K, niw, utility="sharpe", n_samples=1000, seed=s),
        f"TS-NIW joint posterior ({memory}w memory)": lambda s: NIWThompson(
            K, niw, discount=gamma, utility="sharpe", n_samples=1000, seed=s
        ),
        f"Bayesian mean-variance (NIW, {memory}w memory)": lambda s: NIWThompson(
            K, niw, discount=gamma, allocation="mean_variance", risk_aversion=RISK_AVERSION, seed=s
        ),
        "Hedge (exp. weights, eta=0.1)": lambda s: Hedge(K, learning_rate=0.1, scale=scale, seed=s),
        f"Hedge discounted ({memory}w memory)": lambda s: Hedge(K, learning_rate=0.1, scale=scale, discount=gamma, seed=s),
        "EXP3 (bandit feedback, one arm a week)": lambda s: Exp3(K, gamma=0.1, scale=3.0 * scale, seed=s),
        f"Plug-in mean-variance ({memory}w window)": lambda s: PlugInMeanVariance(
            K, window=memory, risk_aversion=RISK_AVERSION, seed=s
        ),
        "Follow-the-leader (52w Sharpe)": lambda s: FollowTheLeader(K, window=52, criterion="sharpe", seed=s),
        "Equal weight": lambda s: EqualWeight(K, seed=s),
        f"Oracle: best arm in hindsight ({best_name})": lambda s: FixedArm(K, best_arm),
    }


STOCHASTIC = ("TS-NIG", "TS-BOCPD", "TS-NIW", "EXP3")
BANDIT_FEEDBACK = ("EXP3",)  # run with true bandit feedback, one arm per period


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=str, default=None, help="CSV of prices (dates x tickers); default = bundled")
    ap.add_argument("--index", type=str, default=None, help="CSV with a benchmark index; default = bundled S&P 500")
    ap.add_argument("--cost-bps", type=float, default=10.0, help="transaction cost per unit turnover")
    ap.add_argument("--target-vol", type=float, default=0.10, help="annualised vol target per arm")
    ap.add_argument("--rebalance", type=int, default=5, help="decision period in trading days")
    ap.add_argument("--memory", type=int, default=104, help="forgetting horizon in periods (weeks by default)")
    ap.add_argument("--seeds", type=int, default=20, help="seeds for the stochastic policies")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    n_seeds = 4 if args.quick else args.seeds
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    viz.set_style()
    t0 = time.perf_counter()

    # ------------------------------------------------------------------ data
    prices = load_prices(args.data)
    index = load_index(args.index) if (args.index or args.data is None) else None
    print(f"prices: {prices.shape[0]} days x {prices.shape[1]} assets, {prices.index[0].date()} -> {prices.index[-1].date()}")
    fig, _ = viz.plot_universe(prices, index, title="The 20-stock universe, 1990-2022 (survivorship-biased by construction)")
    viz.savefig(fig, FIG / "bt_universe.png")

    # ------------------------------------------------------------------ arms
    strategies = default_arms()
    panel = build_arms(prices, strategies, target_vol=args.target_vol, cost_bps=args.cost_bps)
    start = panel.first_active_date()
    R = panel.returns.loc[start:]
    K = panel.n_arms
    print(f"arms active from {start.date()}: {panel.names}")
    arm_stats = summary(R, turnover=panel.turnover.loc[start:])
    arm_stats["PSR(>0)"] = [probabilistic_sharpe_ratio(R[c]) for c in R.columns]
    arm_stats.index.name = "arm"
    save_table(arm_stats, "arms_summary")
    print(arm_stats.round(2).to_string())
    fig, _ = viz.plot_equity(R, title=f"The six arms, each vol-targeted to {args.target_vol:.0%} a year, net of {args.cost_bps:.0f} bps costs",
                             kind="entity")
    viz.savefig(fig, FIG / "bt_arms_equity.png")
    # non-stationarity: Sharpe by sub-period
    years = R.index.year
    edges = list(range((years.min() // 5) * 5, years.max() + 5, 5))
    cols = {}
    for a, b in zip(edges[:-1], edges[1:]):
        chunk = R[(years >= a) & (years < b)]
        if len(chunk) > 200:
            cols[f"{max(a, years.min())}-{min(b - 1, years.max())}"] = sharpe(chunk)
    by_period = pd.DataFrame(cols)
    by_period.index.name = "arm"
    save_table(by_period, "arms_sharpe_by_period")
    fig, _ = viz.plot_heatmap(by_period, title="Annualised Sharpe ratio of each arm by five-year block", center=0.0,
                              cbar_label="Sharpe")
    viz.savefig(fig, FIG / "bt_arms_sharpe_by_period.png")
    fig, _ = viz.plot_rolling_sharpe(R, window=3 * PERIODS_PER_YEAR, title="Rolling 3-year Sharpe ratio of each arm", kind="entity")
    viz.savefig(fig, FIG / "bt_arms_rolling_sharpe.png")

    # --------------------------------------------------------------- bandits
    L = args.rebalance
    scale = args.target_vol * np.sqrt(L / PERIODS_PER_YEAR)  # per-period reward scale of a vol-targeted arm
    prior = NIGPrior.from_scale(scale)
    best_name = sharpe(R).idxmax()
    best_arm = panel.names.index(best_name)
    policies = make_policies(K, prior, args.memory, best_arm, best_name, scale)
    headline = f"TS-NIG discount ({args.memory}w memory)"

    runs: dict[str, list] = {}
    for name, factory in policies.items():
        seeds = range(n_seeds) if name.startswith(STOCHASTIC) else [0]
        if name.startswith(BANDIT_FEEDBACK):
            kw = dict(feedback="bandit", mode="select")
        else:
            kw = dict(feedback="full", mode="allocate")
        runs[name] = [run_bandit(panel, factory(s), rebalance_every=L, name=name, **kw) for s in seeds]
        sr = [sharpe(r.returns) for r in runs[name]]
        print(f"  {name:<44s} Sharpe {np.mean(sr):5.2f} +/- {np.std(sr):4.2f}  ({len(sr)} seeds)")

    # reference: the index, not vol-targeted, over the same window
    if index is not None:
        spx = index.reindex(panel.returns.index).ffill().pct_change().fillna(0.0).loc[runs[headline][0].returns.index]
        spx.name = f"S&P 500 (index, {spx.std() * np.sqrt(252):.0%} vol)"

    # summary table: mean and sd across seeds
    rows = []
    for name, rs in runs.items():
        stats = pd.DataFrame([summary(r.returns, turnover=r.turnover).iloc[0] for r in rs])
        row = stats.mean()
        row["Sharpe sd (seeds)"] = stats["Sharpe"].std(ddof=0) if len(rs) > 1 else 0.0
        row["PSR vs EW"] = np.mean([probabilistic_sharpe_ratio(r.returns, sharpe(runs["Equal weight"][0].returns)) for r in rs])
        row["seeds"] = len(rs)
        rows.append(row.rename(name))
    if index is not None:
        srow = summary(spx.to_frame()).iloc[0]
        srow["PSR vs EW"] = probabilistic_sharpe_ratio(spx, sharpe(runs["Equal weight"][0].returns))
        srow["seeds"] = 1
        rows.append(srow.rename(spx.name))
    table = pd.DataFrame(rows)
    table.index.name = "policy"
    save_table(table, "policies_summary")
    print(table[["CAGR", "Vol", "Sharpe", "Sharpe sd (seeds)", "MaxDD", "Turnover/yr", "PSR vs EW"]].round(3).to_string())

    # pick the median-Sharpe seed of each stochastic policy for the plots
    def median_run(rs):
        sr = np.array([sharpe(r.returns) for r in rs])
        return rs[int(np.argsort(sr)[len(sr) // 2])]

    shown = {name: median_run(rs) for name, rs in runs.items()}
    rets = pd.DataFrame({name: r.returns for name, r in shown.items()})
    if index is not None:
        rets[spx.name] = spx
    main_cols = [headline, "TS-NIG (no forgetting)", "Follow-the-leader (52w Sharpe)", "Equal weight",
                 next(n for n in runs if n.startswith("Oracle"))] + ([spx.name] if index is not None else [])
    fig, _ = viz.plot_equity(rets[main_cols], title="Bandit allocation vs benchmarks (median seed), net of costs")
    viz.savefig(fig, FIG / "bt_equity.png")
    fig, _ = viz.plot_equity(rets[[c for c in rets.columns if c.startswith(("TS-NIG", "TS-BOCPD", "TS-NIW", "Bayesian"))]],
                             title="The Bayesian policies compared (median seed)")
    viz.savefig(fig, FIG / "bt_equity_bayesian.png")
    fig, _ = viz.plot_equity(rets[[c for c in rets.columns if c.startswith(("Hedge", "EXP3", "Plug-in", "Follow", "Equal"))]],
                             title="Online-learning and classical baselines")
    viz.savefig(fig, FIG / "bt_equity_baselines.png")
    fig, _ = viz.plot_drawdowns(rets[[headline, "Equal weight", main_cols[-2]] + ([spx.name] if index is not None else [])],
                                title="Drawdowns")
    viz.savefig(fig, FIG / "bt_drawdowns.png")
    fig, _ = viz.plot_rolling_sharpe(rets[[headline, "Equal weight", "Follow-the-leader (52w Sharpe)"]],
                                     title="Rolling 1-year Sharpe: bandit vs equal weight vs follow-the-leader")
    viz.savefig(fig, FIG / "bt_rolling_sharpe.png")
    hr = shown[headline]
    fig, _ = viz.plot_weights(hr.weights, title=f"{headline}: capital allocation across arms (monthly average)")
    viz.savefig(fig, FIG / "bt_weights.png")
    fig, _ = viz.plot_weights(shown["TS-NIG (no forgetting)"].weights, title="TS-NIG without forgetting: allocation across arms")
    viz.savefig(fig, FIG / "bt_weights_noforget.png")
    ann = PERIODS_PER_YEAR / L
    fig, ax = viz.plot_snapshot_bands(hr, scale=ann, title=f"{headline}: posterior mean of each arm's annualised return (90% band)",
                                      ylabel="annualised return")
    viz.savefig(fig, FIG / "bt_posterior_bands.png")
    reg = pd.DataFrame({name: realised_regret(shown[name].returns, R.loc[shown[name].returns.index])
                        for name in [headline, "TS-NIG (no forgetting)", "Follow-the-leader (52w Sharpe)", "Equal weight"]})
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for i, col in enumerate(reg.columns):
        ax.plot(reg.index, reg[col], label=col, **viz.color_for(col, i, kind="policy"))
    ax.axhline(0, color=viz.GRAYS["axis"], lw=0.8)
    ax.set_title(f"Realised regret: log-wealth gap to the best arm in hindsight ({best_name})", loc="left")
    ax.set_ylabel("log-wealth gap")
    ax.legend()
    viz.savefig(fig, FIG / "bt_realised_regret.png")
    sr_series = table["Sharpe"].drop(index=[c for c in table.index if c.startswith("Oracle")])
    fig, ax = viz.plot_bar(sr_series.sort_values(ascending=False), title="Sharpe ratio by policy (mean over seeds)", ylabel="Sharpe")
    viz.savefig(fig, FIG / "bt_sharpe_bars.png")

    # ----------------------------------------------------------- sensitivity
    print("\nsensitivity: discount x utility")
    grid_seeds = 2 if args.quick else 5
    gammas = [1.0, 0.995, 0.99, 0.98, 0.95] if not args.quick else [1.0, 0.99]
    utils = ["mean", "mean_variance", "sharpe"]
    grid = pd.DataFrame(index=[f"gamma={g}" for g in gammas], columns=utils, dtype=float)
    candidates = {}  # seed-0 returns of the Sharpe-utility candidates, for the walk-forward selection below
    trial_sharpes = []  # every configuration tried, for the deflated Sharpe ratio
    for g in gammas:
        for u in utils:
            srs = []
            for s in range(grid_seeds):
                # risk aversion 3 (per-period units): the variance penalty of a 1.4%-vol weekly arm is ~0.06%, the
                # same order of magnitude as the arms' mean weekly returns, so the trade-off actually bites
                pol = NIGThompson(K, prior, discount=g, utility=u, risk_aversion=3.0, n_samples=600, seed=s)
                run = run_bandit(panel, pol, rebalance_every=L, keep_snapshots=False)
                srs.append(sharpe(run.returns))
                if u == "sharpe" and s == 0:
                    candidates[f"gamma={g}"] = run.returns
            grid.loc[f"gamma={g}", u] = float(np.mean(srs))
            trial_sharpes.append(float(np.mean(srs)))
    grid.index.name = "discount"
    save_table(grid, "sensitivity_discount_utility")
    fig, _ = viz.plot_heatmap(grid, title="Sharpe ratio: forgetting factor x utility (mean of seeds)", cbar_label="Sharpe")
    viz.savefig(fig, FIG / "bt_sensitivity_discount_utility.png")

    print("sensitivity: rebalance frequency x feedback")
    freqs = [1, 5, 21] if not args.quick else [5, 21]
    fb = pd.DataFrame(index=[f"every {f} days" for f in freqs], columns=["full information", "bandit feedback"], dtype=float)
    for f in freqs:
        pr = NIGPrior.from_scale(args.target_vol * np.sqrt(f / PERIODS_PER_YEAR))
        mem = max(10, int(round(args.memory * L / f)))
        for mode_name, feedback in (("full information", "full"), ("bandit feedback", "bandit")):
            srs = []
            for s in range(grid_seeds):
                pol = NIGThompson(K, pr, discount=1.0 - 1.0 / mem, utility="sharpe", n_samples=600, seed=s)
                srs.append(sharpe(run_bandit(panel, pol, rebalance_every=f, feedback=feedback, keep_snapshots=False).returns))
            fb.loc[f"every {f} days", mode_name] = float(np.mean(srs))
            trial_sharpes.append(float(np.mean(srs)))
    fb.index.name = "rebalance"
    save_table(fb, "sensitivity_frequency_feedback")
    fig, _ = viz.plot_heatmap(fb, title="Sharpe ratio: decision frequency x feedback mode", cbar_label="Sharpe")
    viz.savefig(fig, FIG / "bt_sensitivity_frequency_feedback.png")

    print("sensitivity: transaction costs")
    costs = [0.0, 5.0, 10.0, 20.0, 40.0] if not args.quick else [0.0, 20.0]
    cost_rows = []
    for c in costs:
        pc = build_arms(prices, default_arms(), target_vol=args.target_vol, cost_bps=c)
        ts_sr = np.mean([sharpe(run_bandit(pc, NIGThompson(K, prior, discount=1.0 - 1.0 / args.memory, utility="sharpe",
                                                               n_samples=600, seed=s), rebalance_every=L, keep_snapshots=False).returns)
                         for s in range(grid_seeds)])
        ew_sr = sharpe(run_bandit(pc, EqualWeight(K), rebalance_every=L, keep_snapshots=False).returns)
        ftl_sr = sharpe(run_bandit(pc, FollowTheLeader(K, 52, "sharpe"), rebalance_every=L, keep_snapshots=False).returns)
        cost_rows.append({"cost_bps": c, headline: ts_sr, "Equal weight": ew_sr, "Follow-the-leader (52w Sharpe)": ftl_sr})
    cost_tab = pd.DataFrame(cost_rows).set_index("cost_bps")
    save_table(cost_tab, "sensitivity_costs")
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for i, col in enumerate(cost_tab.columns):
        ax.plot(cost_tab.index, cost_tab[col], marker="o", ms=4, label=col, **viz.color_for(col, i, kind="policy"))
    ax.set_xlabel("one-way transaction cost (bps of traded notional)")
    ax.set_ylabel("Sharpe ratio")
    ax.set_title("Sharpe ratio vs transaction costs", loc="left")
    ax.legend()
    viz.savefig(fig, FIG / "bt_sensitivity_costs.png")

    # ------------------------------------------------------- statistical validation
    print("\nvalidation: block bootstrap, deflated Sharpe, placebo permutations, walk-forward selection")
    n_boot = 300 if args.quick else 2000
    val_cols = [c for c in rets.columns if not c.startswith("Oracle")]
    boot = bootstrap_sharpe(rets[val_cols], n_boot=n_boot, mean_block=21.0, level=0.95, seed=0)
    boot.index.name = "policy"
    save_table(boot, "validation_bootstrap_sharpe", "{:.3f}")
    diffs = {}
    for name in [headline, "TS-NIG (no forgetting)", "TS-NIW joint posterior (no forgetting)",
                 f"TS-NIW joint posterior ({args.memory}w memory)", "Follow-the-leader (52w Sharpe)",
                 "Hedge (exp. weights, eta=0.1)", f"Plug-in mean-variance ({args.memory}w window)"]:
        diffs[name] = bootstrap_sharpe_difference(rets[name], rets["Equal weight"], n_boot=n_boot, mean_block=21.0, seed=1)
    diff_tab = pd.DataFrame(diffs).T[["difference", "CI low", "CI high", "se", "p_value"]]
    diff_tab.index.name = "policy minus equal weight"
    save_table(diff_tab, "validation_bootstrap_difference", "{:.3f}")
    print(diff_tab.round(3).to_string())
    # the main stochastic configurations count as trials too
    for name in runs:
        if name.startswith(("TS-", "Bayesian")):
            trial_sharpes.append(float(table.loc[name, "Sharpe"]))
    dsr = deflated_sharpe_ratio(rets[headline], trial_sharpes)
    print("deflated Sharpe ratio:", {k: round(v, 4) for k, v in dsr.items()})

    n_perm = 10 if args.quick else 100
    placebo = {}
    for freq, label in (("YE", "yearly"), ("QE", "quarterly")):
        res = placebo_test(panel, lambda s: NIGThompson(K, prior, discount=1.0 - 1.0 / args.memory, utility="sharpe",
                                                        n_samples=400, seed=s),
                           rets[headline], rets["Equal weight"], n_permutations=n_perm, freq=freq, rebalance_every=L, seed=7)
        placebo[label] = res
        print(f"placebo ({label} shuffles): {res.summary}")
    placebo_tab = pd.DataFrame({k: v.summary for k, v in placebo.items()}).T
    placebo_tab.index.name = "shuffle block"
    save_table(placebo_tab, "validation_placebo", "{:.3f}")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (label, res) in zip(axes, placebo.items()):
        ax.hist(res.placebo, bins=20, color=viz.PALETTE[0], alpha=0.75, label="shuffled arm labels")
        ax.axvline(res.observed, color=viz.PALETTE[1], lw=2, label=f"real data ({res.observed:.2f})")
        ax.axvline(res.benchmark, color=viz.GRAYS["secondary"], ls="--", lw=1.2, label=f"equal weight ({res.benchmark:.2f})")
        ax.set_title(f"{label} shuffles: p = {res.p_value:.2f}", loc="left")
        ax.set_xlabel("Sharpe ratio of the bandit")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("permutations")
    fig.suptitle("Placebo test: the bandit on data whose arm identities were shuffled", x=0.01, ha="left", fontsize=11.5,
                 fontweight="bold")
    viz.savefig(fig, FIG / "bt_placebo.png")

    wf = walk_forward_select(pd.DataFrame(candidates), select_freq="YE", min_history_years=3.0)
    wf_stats = summary(pd.concat([wf.returns.rename("Walk-forward gamma selection"), rets[headline], rets["TS-NIG (no forgetting)"],
                                  rets["Equal weight"]], axis=1))
    wf_stats.index.name = "policy"
    save_table(wf_stats, "validation_walk_forward")
    wf.choices.rename("choice").to_csv(TAB / "validation_walk_forward_choices.csv")
    print("walk-forward composite Sharpe:", round(sharpe(wf.returns), 3), wf.choice_counts.to_dict())
    fig, ax = plt.subplots(figsize=(7.6, 2.6))
    years = [str(p) for p in wf.choices.index]
    labels = sorted(set(wf.choices.values), key=lambda x: (x.startswith("equal"), x))
    codes = [labels.index(c) for c in wf.choices.values]
    ax.bar(years, [1] * len(years), color=[viz.PALETTE[i % 8] if not labels[i].startswith("equal") else viz.GRAYS["axis"] for i in codes], width=0.9)
    for i, lab in enumerate(labels):
        ax.bar([], [], color=viz.PALETTE[i % 8] if not lab.startswith("equal") else viz.GRAYS["axis"], label=lab)
    ax.set_yticks([])
    ax.set_xticks(range(0, len(years), 3))
    ax.set_xticklabels(years[::3], rotation=0, fontsize=8)
    ax.set_title("Walk-forward selection: which forgetting factor was in use each year (chosen on past data only)", loc="left")
    ax.legend(ncol=min(6, len(labels)), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    viz.savefig(fig, FIG / "bt_walk_forward.png")

    sub = sharpe_by_period(rets[[headline, "TS-NIG (no forgetting)", "TS-NIW joint posterior (no forgetting)",
                                 "Follow-the-leader (52w Sharpe)", "Equal weight"]])
    sub.index.name = "policy"
    save_table(sub, "policies_sharpe_by_period")
    fig, _ = viz.plot_heatmap(sub, title="Sharpe ratio of the main policies by five-year block", center=0.0, cbar_label="Sharpe")
    viz.savefig(fig, FIG / "bt_policies_sharpe_by_period.png")

    # forest plot of the bootstrap intervals
    fig, ax = plt.subplots(figsize=(7.6, 0.5 + 0.38 * len(boot)))
    order = boot["Sharpe"].sort_values().index
    y = np.arange(len(order))
    for yi, name in zip(y, order):
        st = viz.color_for(name, list(boot.index).index(name), kind="policy")
        ax.plot([boot.loc[name, "CI low"], boot.loc[name, "CI high"]], [yi, yi], color=st["color"], lw=2)
        ax.plot(boot.loc[name, "Sharpe"], yi, "o", color=st["color"], ms=5)
    ax.set_yticks(y)
    ax.set_yticklabels([str(n) for n in order], fontsize=8)
    ax.axvline(boot.loc["Equal weight", "Sharpe"], color=viz.GRAYS["axis"], ls="--", lw=0.9)
    ax.set_xlabel("annualised Sharpe ratio (point estimate and 95% block-bootstrap interval)")
    ax.set_title("How sure are we? Bootstrap intervals of the Sharpe ratio (paired resamples)", loc="left")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    viz.savefig(fig, FIG / "bt_bootstrap_forest.png")

    # ---------------------------------------------------------------- results
    results = {
        "data": {"start": str(prices.index[0].date()), "end": str(prices.index[-1].date()), "n_assets": int(prices.shape[1]),
                 "bandit_start": str(start.date())},
        "config": {"cost_bps": args.cost_bps, "target_vol": args.target_vol, "rebalance_every": L, "memory": args.memory,
                   "seeds": n_seeds, "prior": {"mean": prior.mean, "kappa": prior.kappa, "alpha": prior.alpha, "beta": prior.beta}},
        "arms": json.loads(arm_stats.round(4).to_json(orient="index")),
        "policies": json.loads(table.round(4).to_json(orient="index")),
        "best_arm": best_name,
        "headline": headline,
        "sensitivity": {
            "discount_utility": json.loads(grid.round(3).to_json(orient="index")),
            "frequency_feedback": json.loads(fb.round(3).to_json(orient="index")),
            "costs": json.loads(cost_tab.round(3).to_json(orient="index")),
        },
        "validation": {
            "bootstrap": json.loads(boot.round(4).to_json(orient="index")),
            "difference_vs_ew": json.loads(diff_tab.round(4).to_json(orient="index")),
            "deflated_sharpe": dsr,
            "placebo": {k: v.summary for k, v in placebo.items()},
            "walk_forward": {"sharpe": float(sharpe(wf.returns)), "choices": wf.choice_counts.to_dict(),
                             "stats": json.loads(wf_stats.round(4).to_json(orient="index"))},
            "sharpe_by_period": json.loads(sub.round(3).to_json(orient="index")),
            "n_boot": n_boot,
            "n_permutations": n_perm,
        },
    }
    with open(TAB / "backtest_results.json", "w") as fh:
        json.dump(results, fh, indent=1)
    # weights of the headline run, for the notebook / guide
    hr.weights.resample("ME").mean().round(4).to_csv(TAB / "headline_weights_monthly.csv")
    rets.round(6).to_csv(TAB / "policy_daily_returns.csv")
    print(f"\ndone in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
