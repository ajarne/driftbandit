#!/usr/bin/env python3
"""Robustness study: a second universe and a Monte-Carlo over synthetic markets.

    python scripts/run_robustness.py            # ~6 min on two cores
    python scripts/run_robustness.py --quick    # a few markets, fewer seeds

Part A re-runs the main policies on the bundled factor-ETF universe
(five ETFs, 2014-2022) with exactly the same recipe as the 20-stock study.

Part B simulates many 20-year, 20-asset markets with a hidden Markov chain
of regimes (bull / trend / mean-reversion / crash) in which the best arm
genuinely rotates, runs the whole pipeline on each, and reports the
*distribution* of outcomes per policy - the setting in which forgetting
should pay.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from driftbandit import plotting as viz  # noqa: E402
from driftbandit.backtest import bootstrap_sharpe, build_arms, run_bandit, sharpe, summary  # noqa: E402
from driftbandit.data import load_factor_etfs  # noqa: E402
from driftbandit.policies import (  # noqa: E402
    BOCPDThompson,
    EqualWeight,
    FixedArm,
    FollowTheLeader,
    Hedge,
    NIGThompson,
    NIWThompson,
)
from driftbandit.posteriors import NIGPrior, NIWPrior  # noqa: E402
from driftbandit.strategies import default_arms  # noqa: E402
from driftbandit.synthetic import DEFAULT_REGIMES, simulate_market  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_backtest import save_table  # noqa: E402

FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
L = 5
MEMORY = 104
TARGET_VOL = 0.10
COST_BPS = 10.0


def policy_set(K: int, scale: float, best_arm: int, n_samples: int = 400):
    prior = NIGPrior.from_scale(scale)
    niw = NIWPrior.from_scale(K, scale)
    g = 1.0 - 1.0 / MEMORY
    return {
        "TS-NIG (no forgetting)": lambda s: NIGThompson(K, prior, utility="sharpe", n_samples=n_samples, seed=s),
        f"TS-NIG discount ({MEMORY}w memory)": lambda s: NIGThompson(K, prior, discount=g, utility="sharpe", n_samples=n_samples, seed=s),
        f"TS-NIG window ({MEMORY}w)": lambda s: NIGThompson(K, prior, window=MEMORY, utility="sharpe", n_samples=n_samples, seed=s),
        f"TS-BOCPD (hazard 1/{MEMORY})": lambda s: BOCPDThompson(K, prior, hazard=1.0 / MEMORY, max_run_length=4 * MEMORY,
                                                                  utility="sharpe", n_samples=n_samples, seed=s),
        f"TS-NIW joint posterior ({MEMORY}w memory)": lambda s: NIWThompson(K, niw, discount=g, utility="sharpe", n_samples=n_samples, seed=s),
        "Hedge (exp. weights, eta=0.1)": lambda s: Hedge(K, learning_rate=0.1, scale=scale, seed=s),
        f"Hedge discounted ({MEMORY}w memory)": lambda s: Hedge(K, learning_rate=0.1, scale=scale, discount=g, seed=s),
        "Follow-the-leader (52w Sharpe)": lambda s: FollowTheLeader(K, window=52, criterion="sharpe", seed=s),
        "Equal weight": lambda s: EqualWeight(K, seed=s),
        "Oracle: best arm in hindsight": lambda s: FixedArm(K, best_arm),
    }


# --------------------------------------------------------------------------- #
# Part A: the factor-ETF universe
# --------------------------------------------------------------------------- #
def part_a(quick: bool) -> dict:
    print("\n[A] factor-ETF universe (MTUM, QUAL, SIZE, USMV, VLUE), 2014-2022")
    prices = load_factor_etfs()
    panel = build_arms(prices, default_arms(prices.shape[1]), target_vol=TARGET_VOL, cost_bps=COST_BPS)
    start = panel.first_active_date()
    R = panel.returns.loc[start:]
    arm_stats = summary(R, turnover=panel.turnover.loc[start:])
    arm_stats.index.name = "arm"
    save_table(arm_stats, "rb_factor_arms")
    print(arm_stats[["CAGR", "Vol", "Sharpe", "MaxDD", "Turnover/yr"]].round(2).to_string())
    scale = TARGET_VOL * np.sqrt(L / 252)
    best = int(np.argmax(sharpe(R).to_numpy()))
    pols = policy_set(panel.n_arms, scale, best, n_samples=1000)
    rets, turns = {}, {}
    for name, f in pols.items():
        run = run_bandit(panel, f(0), rebalance_every=L, keep_snapshots=False, name=name)
        rets[name], turns[name] = run.returns, run.turnover
        print(f"  {name:<44s} Sharpe {sharpe(run.returns):5.2f}")
    rets = pd.DataFrame(rets)
    tab = summary(rets, turnover=pd.DataFrame(turns))
    boot = bootstrap_sharpe(rets.drop(columns=["Oracle: best arm in hindsight"]), n_boot=300 if quick else 2000, seed=0)
    tab["CI low"] = boot["CI low"]
    tab["CI high"] = boot["CI high"]
    tab.index.name = "policy"
    save_table(tab, "rb_factor_policies")
    fig, _ = viz.plot_equity(rets[[f"TS-NIG discount ({MEMORY}w memory)", "TS-NIG (no forgetting)", "Hedge (exp. weights, eta=0.1)",
                                   "Follow-the-leader (52w Sharpe)", "Equal weight", "Oracle: best arm in hindsight"]],
                             title="Factor-ETF universe (2014-2022): bandit allocation vs benchmarks", log=False)
    viz.savefig(fig, FIG / "rb_factor_equity.png")
    fig, _ = viz.plot_equity(R, title="Factor-ETF universe: the six arms", kind="entity", log=False)
    viz.savefig(fig, FIG / "rb_factor_arms_equity.png")
    return {"arms": json.loads(arm_stats.round(4).to_json(orient="index")),
            "policies": json.loads(tab.round(4).to_json(orient="index")),
            "start": str(start.date()), "end": str(prices.index[-1].date()), "best_arm": panel.names[best]}


# --------------------------------------------------------------------------- #
# Part B: Monte-Carlo over synthetic regime-switching markets
# --------------------------------------------------------------------------- #
def one_market(args):
    seed, n_years, n_samples = args
    prices, regimes = simulate_market(20, 252 * n_years, seed=seed)
    panel = build_arms(prices, default_arms(20), target_vol=TARGET_VOL, cost_bps=COST_BPS)
    start = panel.first_active_date()
    R = panel.returns.loc[start:]
    scale = TARGET_VOL * np.sqrt(L / 252)
    best = int(np.argmax(sharpe(R).to_numpy()))
    pols = policy_set(panel.n_arms, scale, best, n_samples=n_samples)
    out = {"seed": seed, "sharpe": {}, "maxdd": {}, "turnover": {}, "by_regime": {}}
    reg = regimes.loc[R.index]
    for name, f in pols.items():
        run = run_bandit(panel, f(seed), rebalance_every=L, keep_snapshots=False, name=name)
        st = summary(run.returns, turnover=run.turnover).iloc[0]
        out["sharpe"][name] = float(st["Sharpe"])
        out["maxdd"][name] = float(st["MaxDD"])
        out["turnover"][name] = float(st["Turnover/yr"])
        # daily returns pooled by regime, summed later across markets
        out["by_regime"][name] = {r: run.returns[reg == r].to_numpy().tolist() for r in reg.unique()}
    out["regime_share"] = reg.value_counts(normalize=True).to_dict()
    out["arm_sharpe"] = sharpe(R).to_dict()
    return out


def part_b(quick: bool, n_jobs: int) -> dict:
    n_markets = 6 if quick else 40
    n_years = 10 if quick else 20
    print(f"\n[B] Monte-Carlo: {n_markets} synthetic markets x {n_years} years x 20 assets")
    # design check: which arm each regime favours
    rows = {}
    for r in DEFAULT_REGIMES:
        p, _ = simulate_market(20, 252 * (4 if quick else 8), seed=2, fixed_regime=r.name)
        pan = build_arms(p, default_arms(20), target_vol=TARGET_VOL, cost_bps=COST_BPS)
        rows[r.name] = sharpe(pan.returns.loc[pan.first_active_date():])
    design = pd.DataFrame(rows)
    design.index.name = "arm"
    save_table(design, "rb_mc_regime_design")
    print(design.round(2).to_string())
    fig, _ = viz.plot_heatmap(design, title="Which arm each synthetic regime favours (Sharpe in single-regime markets)",
                              center=0.0, cbar_label="Sharpe")
    viz.savefig(fig, FIG / "rb_mc_regime_design.png")

    t0 = time.perf_counter()
    jobs = [(seed, n_years, 400) for seed in range(n_markets)]
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            results = list(ex.map(one_market, jobs))
    else:
        results = [one_market(j) for j in jobs]
    print(f"  simulated and backtested in {time.perf_counter() - t0:.0f}s")

    names = list(results[0]["sharpe"])
    S = pd.DataFrame([r["sharpe"] for r in results], index=[r["seed"] for r in results])
    DD = pd.DataFrame([r["maxdd"] for r in results], index=S.index)
    TO = pd.DataFrame([r["turnover"] for r in results], index=S.index)
    ew = S["Equal weight"]
    nf = S["TS-NIG (no forgetting)"]
    rng = np.random.default_rng(0)
    rows = []
    for name in names:
        d = S[name] - ew
        boots = [d.sample(frac=1.0, replace=True, random_state=int(rng.integers(1 << 31))).mean() for _ in range(2000)]
        rows.append({
            "policy": name,
            "Sharpe mean": S[name].mean(), "Sharpe median": S[name].median(),
            "Sharpe q05": S[name].quantile(0.05), "Sharpe q95": S[name].quantile(0.95),
            "MaxDD mean": DD[name].mean(), "Turnover/yr": TO[name].mean(),
            "vs EW mean": d.mean(), "vs EW CI low": np.quantile(boots, 0.025), "vs EW CI high": np.quantile(boots, 0.975),
            "win rate vs EW": float((d > 0).mean()), "win rate vs no-forgetting": float((S[name] > nf).mean()),
        })
    tab = pd.DataFrame(rows).set_index("policy")
    save_table(tab, "rb_mc_summary")
    print(tab[["Sharpe mean", "Sharpe median", "vs EW mean", "vs EW CI low", "vs EW CI high", "win rate vs EW",
               "win rate vs no-forgetting"]].round(3).to_string())
    S.to_csv(TAB / "rb_mc_sharpe_by_market.csv")

    # regime-conditional Sharpe, pooled across markets
    regime_names = [r.name for r in DEFAULT_REGIMES]
    pooled = {}
    for name in names:
        pooled[name] = {}
        for r in regime_names:
            x = np.concatenate([np.asarray(res["by_regime"][name].get(r, [])) for res in results])
            pooled[name][r] = float(x.mean() / x.std(ddof=1) * np.sqrt(252)) if x.size > 50 and x.std() > 0 else np.nan
    by_regime = pd.DataFrame(pooled).T[regime_names]
    by_regime.index.name = "policy"
    save_table(by_regime, "rb_mc_sharpe_by_regime")
    fig, _ = viz.plot_heatmap(by_regime, title="Synthetic markets: Sharpe ratio of each policy inside each regime (pooled)",
                              center=0.0, cbar_label="Sharpe")
    viz.savefig(fig, FIG / "rb_mc_sharpe_by_regime.png")

    # box plot of the Sharpe distribution
    import matplotlib.pyplot as plt

    order = tab["Sharpe median"].sort_values().index
    fig, ax = plt.subplots(figsize=(8.4, 0.5 + 0.42 * len(order)))
    data = [S[n].to_numpy() for n in order]
    box_kw = dict(widths=0.6, patch_artist=True, showfliers=True, medianprops=dict(color=viz.GRAYS["ink"], lw=1.4),
                  flierprops=dict(marker=".", ms=4, alpha=0.6))
    try:  # matplotlib >= 3.11
        bp = ax.boxplot(data, orientation="horizontal", **box_kw)
    except TypeError:  # older matplotlib
        bp = ax.boxplot(data, vert=False, **box_kw)
    for patch, n in zip(bp["boxes"], order):
        patch.set_facecolor(viz.color_for(n, list(order).index(n), kind="policy")["color"])
        patch.set_alpha(0.55)
        patch.set_edgecolor("none")
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([str(n) for n in order], fontsize=8)
    ax.axvline(ew.median(), color=viz.GRAYS["axis"], ls="--", lw=0.9)
    ax.set_xlabel(f"annualised Sharpe ratio across {n_markets} simulated markets")
    ax.set_title("Synthetic regime-switching markets: distribution of outcomes per policy", loc="left")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    viz.savefig(fig, FIG / "rb_mc_sharpe_box.png")

    # one example market: regimes and the discounted bandit's allocation
    prices, regimes = simulate_market(20, 252 * n_years, seed=0)
    panel = build_arms(prices, default_arms(20), target_vol=TARGET_VOL, cost_bps=COST_BPS)
    scale = TARGET_VOL * np.sqrt(L / 252)
    run = run_bandit(panel, NIGThompson(6, NIGPrior.from_scale(scale), discount=1 - 1 / MEMORY, utility="sharpe", seed=0),
                     rebalance_every=L)
    fig, ax = viz.plot_weights(run.weights, title="Example synthetic market: allocation of the discounted bandit")
    reg = regimes.loc[run.weights.index]
    shade = {"bull": "#ffffff00", "trend": "#2a78d6", "meanrev": "#eda100", "crash": "#e34948"}
    changes = reg[reg != reg.shift()].index.tolist() + [reg.index[-1]]
    for a, b in zip(changes[:-1], changes[1:]):
        r = reg.loc[a]
        if r != "bull":
            ax.axvspan(a, b, color=shade[r], alpha=0.12, lw=0)
    ax.set_title("Example synthetic market: allocation of the discounted bandit (shaded: trend, mean-reversion, crash regimes)",
                 loc="left", fontsize=10)
    viz.savefig(fig, FIG / "rb_mc_example_weights.png")

    return {"n_markets": n_markets, "n_years": n_years,
            "summary": json.loads(tab.round(4).to_json(orient="index")),
            "by_regime": json.loads(by_regime.round(3).to_json(orient="index")),
            "design": json.loads(design.round(3).to_json(orient="index")),
            "mean_regime_share": pd.DataFrame([r["regime_share"] for r in results]).mean().round(3).to_dict()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args(argv)
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    viz.set_style()
    t0 = time.perf_counter()
    results = {"factor_etfs": part_a(args.quick), "monte_carlo": part_b(args.quick, args.jobs)}
    with open(TAB / "robustness_results.json", "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"\ndone in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
