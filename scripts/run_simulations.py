#!/usr/bin/env python3
"""Simulation study: how Bayesian bandits behave when markets break the rules.

Runs six experiments on synthetic reward environments where the truth is
known, so regret can be measured exactly, and writes figures to
``reports/figures`` and tables to ``reports/tables``.

    python scripts/run_simulations.py            # full study (~10 min on 2 cores)
    python scripts/run_simulations.py --quick    # a fast smoke version

Experiments
-----------
1. stationary    the textbook case: TS, Bayes-UCB, UCB1 and eps-greedy
2. posteriors    how the posteriors of one TS run sharpen over time
3. low_snr       market-like signal-to-noise: how long until the best arm is found?
4. regime        the best arm rotates: forgetting (discount / window / BOCPD) vs not
5. heavy_tails   Student-t rewards: Gaussian vs robust updates
6. feedback      bandit vs full-information feedback; select vs allocate
7. discount      the cost of forgetting when nothing changes vs when it does
8. correlated    two arms that are the same bet: independent vs joint posteriors
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from driftbandit import plotting as viz  # noqa: E402
from driftbandit.policies import (  # noqa: E402
    UCB1,
    BayesUCB,
    BOCPDThompson,
    DiscountedUCB,
    EpsilonGreedy,
    Exp3,
    Hedge,
    NIGThompson,
    NIWThompson,
    RunLengthNIG,
    SlidingWindowUCB,
)
from driftbandit.posteriors import NIGPrior, NIWPrior  # noqa: E402
from driftbandit.simulation import run_policy, trace_policy  # noqa: E402
from driftbandit.synthetic import (  # noqa: E402
    CorrelatedGaussianEnv,
    GaussianEnv,
    RegimeSwitchingEnv,
    StudentTEnv,
    market_like_means,
)

FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
CACHE = ROOT / "reports" / "cache"
USE_CACHE = True


def cached(key: str, fn, *args, **kwargs):
    """Memoise ``fn(*args, **kwargs)`` on disk so figures can be re-drawn without re-running."""
    path = CACHE / (re.sub(r"[^A-Za-z0-9_.=-]+", "_", key) + ".pkl")
    if USE_CACHE and path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    res = fn(*args, **kwargs)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(res, fh)
    return res


def run_many(exp: str, env, factories: dict, T: int, n_seeds: int, feedback: str, mode: str, n_jobs: int,
             seeds_for=None) -> dict:
    """compare_policies with per-policy disk caching and progress output."""
    out = {}
    for name, f in factories.items():
        ns = seeds_for(name) if seeds_for else n_seeds
        key = f"{exp}__{name}__T{T}_s{ns}_{feedback}_{mode}"
        out[name] = cached(key, run_policy, env, f, T=T, n_seeds=ns, feedback=feedback, mode=mode, name=name, n_jobs=n_jobs)
        m, se = out[name].final_regret()
        print(f"  {name:<44s} final regret {m:10.2f} +/- {se:7.2f}   ({out[name].elapsed:5.1f}s)")
    return out


# --------------------------------------------------------------------------- #
# picklable policy factories (worker processes need to import them)
# --------------------------------------------------------------------------- #
def ts(seed, K, scale=1.0, **kw):
    return NIGThompson(K, NIGPrior.from_scale(scale), seed=seed, **kw)


def bayes_ucb(seed, K, scale=1.0, **kw):
    return BayesUCB(K, NIGPrior.from_scale(scale), seed=seed, **kw)


def ucb1(seed, K, scale=1.0):
    return UCB1(K, scale=scale, seed=seed)


def eps_greedy(seed, K, epsilon=0.1):
    return EpsilonGreedy(K, epsilon, seed=seed)


def bocpd(seed, K, scale=1.0, hazard=1 / 500, max_run_length=600, **kw):
    return BOCPDThompson(K, NIGPrior.from_scale(scale), hazard=hazard, max_run_length=max_run_length, seed=seed, **kw)


def sw_ucb(seed, K, window=100, scale=1.0):
    return SlidingWindowUCB(K, window=window, scale=scale, seed=seed)


def hedge(seed, K, learning_rate=0.1, scale=1.0, discount=1.0):
    return Hedge(K, learning_rate=learning_rate, scale=scale, discount=discount, seed=seed)


def exp3(seed, K, gamma=0.1, scale=3.0):
    return Exp3(K, gamma=gamma, scale=scale, seed=seed)


def niw(seed, K, scale=1.0, **kw):
    return NIWThompson(K, NIWPrior.from_scale(K, scale), seed=seed, **kw)


def d_ucb(seed, K, discount=0.99, scale=1.0):
    return DiscountedUCB(K, discount=discount, scale=scale, seed=seed)


def final_table(results: dict, label: str) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        m, se = res.final_regret()
        rows.append({"experiment": label, "policy": name, "final_regret": m, "se": se,
                     "best_arm_share_last10pct": float(res.best_arm_rate()[-max(1, res.T // 10):].mean()),
                     "seconds": res.elapsed})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def exp_stationary(n_seeds, n_jobs):
    print("\n[1/8] stationary Gaussian arms")
    means = [0.1, 0.2, 0.3, 0.4, 0.5]
    env = GaussianEnv(means, sigma=1.0)
    K, T = len(means), 2000
    factories = {
        "TS-NIG": partial(ts, K=K),
        "Bayes-UCB": partial(bayes_ucb, K=K),
        "UCB1": partial(ucb1, K=K),
        "eps-greedy(0.1)": partial(eps_greedy, K=K, epsilon=0.1),
        "EXP3(0.1)": partial(exp3, K=K, gamma=0.1, scale=3.0),
    }
    res = run_many("stationary", env, factories, T, n_seeds, "bandit", "select", n_jobs)
    fig, ax = viz.plot_regret(res, title="Stationary arms, bandit feedback: cumulative regret")
    viz.savefig(fig, FIG / "sim_stationary_regret.png")
    fig, ax = viz.plot_best_arm_rate(res, title="Stationary arms: share of pulls on the best arm", smooth=25)
    viz.savefig(fig, FIG / "sim_stationary_best_arm.png")
    return final_table(res, "stationary")


def exp_posteriors(n_seeds, n_jobs):
    print("\n[2/8] posterior evolution of one Thompson-sampling run")
    means = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    env = GaussianEnv(means, sigma=1.0)
    pol = NIGThompson(5, NIGPrior.from_scale(1.0), seed=3)
    tr = trace_policy(env, pol, T=1000, seed=3, feedback="bandit", mode="select", snapshot_every=1)
    rounds = [5, 30, 150, 1000]
    params = [tr["snapshots"][r - 1]["params"] for r in rounds]
    names = [f"arm {k} (mu={m:.1f})" for k, m in enumerate(means)]
    fig, _ = viz.plot_posterior_evolution(params, rounds, means, names, xlim=(-1.0, 1.5),
                                          title="Thompson sampling: the posteriors of the five arms over one run")
    viz.savefig(fig, FIG / "sim_posterior_evolution.png")
    # belief bands over time (snapshot every 10 rounds for a lighter plot)
    tr10 = {**tr, "snapshots": tr["snapshots"][9::10], "snapshot_rounds": tr["snapshot_rounds"][9::10]}
    fig, ax = viz.plot_belief_bands(tr10, names, title="Posterior mean and 90% band per arm (dotted = truth)")
    ax.set_ylim(-0.6, 1.1)
    viz.savefig(fig, FIG / "sim_belief_bands.png")
    pulls = np.bincount(tr["chosen"], minlength=5)
    return pd.DataFrame({"experiment": "posteriors", "policy": "TS-NIG", "arm": range(5),
                         "true_mean": means, "pulls_in_1000": pulls})


def exp_low_snr(n_seeds, n_jobs):
    print("\n[3/8] low signal-to-noise (market-like) arms")
    T = 252 * 20  # twenty years of daily rewards
    vol = 0.01
    configs = {
        "2 arms, Sharpe 1.0 vs 0.5": [1.0, 0.5],
        "5 arms, Sharpe 1.0 vs 0.5": [1.0, 0.5, 0.5, 0.5, 0.5],
        "5 arms, Sharpe 1.0 vs 0.7": [1.0, 0.7, 0.7, 0.7, 0.7],
        "5 arms, Sharpe 1.0 vs 0.9": [1.0, 0.9, 0.9, 0.9, 0.9],
    }
    curves, rows = {}, []
    for label, sharpes in configs.items():
        env = GaussianEnv(market_like_means(sharpes, 252, vol), sigma=vol)
        res = cached(f"low_snr__{label}__T{T}_s{n_seeds}", run_policy, env, partial(ts, K=len(sharpes), scale=vol, n_samples=400),
                     T=T, n_seeds=n_seeds, feedback="full", mode="allocate", name=label, n_jobs=n_jobs)
        share = res.best_arm_rate()
        curves[label] = share
        yrs50 = next((i / 252 for i, v in enumerate(share) if v >= 0.5), np.nan)
        yrs90 = next((i / 252 for i, v in enumerate(share) if v >= 0.9), np.nan)
        rows.append({"experiment": "low_snr", "policy": label, "years_to_50pct": yrs50, "years_to_90pct": yrs90,
                     "share_after_5y": share[252 * 5 - 1], "share_after_20y": share[-1], "seconds": res.elapsed})
        print(f"  {label:<36s} 50%: {yrs50:5.1f}y   90%: {yrs90:5.1f}y   share@20y {share[-1]:.2f}  ({res.elapsed:.0f}s)")
    fig, ax = viz.plot_identification(curves, title="Daily rewards, full information: capital on the best arm",
                                      xlabel="years of daily data")
    ax.set_xticks(np.arange(0, T + 1, 252 * 2))
    ax.set_xticklabels([str(int(x / 252)) for x in ax.get_xticks()])
    viz.savefig(fig, FIG / "sim_low_snr_identification.png")
    return pd.DataFrame(rows)


def exp_regime(n_seeds, n_jobs):
    print("\n[4/8] regime switching: the best arm rotates")
    K, period, T = 4, 500, 3000
    regimes = 0.5 * np.eye(K)
    env = RegimeSwitchingEnv(regimes, change_every=period, sigma=1.0)
    factories = {
        "TS-NIG (no forgetting)": partial(ts, K=K),
        "TS-NIG discount 0.99": partial(ts, K=K, discount=0.99),
        "TS-NIG window 100": partial(ts, K=K, window=100),
        "TS-BOCPD (hazard 1/500)": partial(bocpd, K=K, hazard=1 / 500, max_run_length=600),
        "SW-UCB(100)": partial(sw_ucb, K=K, window=100),
        "D-UCB(0.99)": partial(d_ucb, K=K, discount=0.99),
        "Hedge(0.1) discount 0.99": partial(hedge, K=K, learning_rate=0.1, discount=0.99),
    }
    seeds_bocpd = max(10, n_seeds // 2)
    res = run_many("regime", env, factories, T, n_seeds, "full", "select", n_jobs,
                   seeds_for=lambda name: seeds_bocpd if "BOCPD" in name else n_seeds)
    cps = env.change_points(T)
    fig, ax = viz.plot_regret(res, title="Best arm rotates every 500 rounds: cumulative regret", change_points=cps)
    viz.savefig(fig, FIG / "sim_regime_regret.png")
    fig, ax = viz.plot_best_arm_rate(res, title="Share of pulls on the *current* best arm", change_points=cps, smooth=25)
    viz.savefig(fig, FIG / "sim_regime_best_arm.png")

    # run-length posterior of one arm under BOCPD
    rng = np.random.default_rng(0)
    arm = RunLengthNIG(NIGPrior.from_scale(1.0), hazard=1 / 500, max_run_length=600)
    rl_hist, rewards = [], []
    env1 = RegimeSwitchingEnv(np.array([[0.5], [0.0], [-0.5], [0.0]]), change_every=period, sigma=1.0)
    for t in range(2000):
        r = env1.draw(t, rng)[0]
        arm.observe(r)
        rewards.append(r)
        rl_hist.append(arm.run_length_probs[:700].copy())
    fig, _ = viz.plot_runlength_heatmap(np.vstack(rl_hist), np.array(rewards), change_points=env1.change_points(2000),
                                        title="BOCPD on one arm: run-length posterior resets at each regime change")
    viz.savefig(fig, FIG / "sim_bocpd_runlength.png")
    return final_table(res, "regime")


def exp_heavy_tails(n_seeds, n_jobs):
    print("\n[5/8] heavy-tailed rewards")
    means = [0.1, 0.2, 0.3, 0.4, 0.5]
    K, T = 5, 2000
    envs = {"Gaussian noise": GaussianEnv(means, sigma=1.0), "Student-t(3) noise": StudentTEnv(means, sigma=1.0, df=3.0)}
    factories = {
        "TS-NIG (Gaussian update)": partial(ts, K=K),
        "TS-NIG robust (t, nu=4)": partial(ts, K=K, robust_df=4.0),
        "Bayes-UCB": partial(bayes_ucb, K=K),
        "UCB1": partial(ucb1, K=K),
    }
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    tables = []
    for ax, (env_name, env) in zip(axes, envs.items()):
        res = run_many(f"heavy_tails_{env_name}", env, factories, T, n_seeds, "bandit", "select", n_jobs)
        viz.plot_regret(res, title=env_name, ax=ax)
        tables.append(final_table(res, f"heavy_tails/{env_name}"))
    axes[1].set_ylabel("")
    fig.suptitle("Same arms, same policies - only the tails differ", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    viz.savefig(fig, FIG / "sim_heavy_tails_regret.png")
    return pd.concat(tables, ignore_index=True)


def exp_feedback(n_seeds, n_jobs):
    print("\n[6/8] feedback mode and acting mode")
    means = [0.1, 0.2, 0.3, 0.4, 0.5]
    env = GaussianEnv(means, sigma=1.0)
    K, T = 5, 2000
    combos = {
        "bandit feedback, select one arm": dict(feedback="bandit", mode="select"),
        "bandit feedback, allocate (prob. matching)": dict(feedback="bandit", mode="allocate"),
        "full information, select one arm": dict(feedback="full", mode="select"),
        "full information, allocate (prob. matching)": dict(feedback="full", mode="allocate"),
    }
    res = {}
    for name, kw in combos.items():
        res[name] = cached(f"feedback__{name}__T{T}_s{n_seeds}", run_policy, env, partial(ts, K=K, n_samples=300), T=T,
                           n_seeds=n_seeds, name=name, n_jobs=n_jobs, **kw)
        m, se = res[name].final_regret()
        print(f"  {name:<44s} final regret {m:8.2f} +/- {se:5.2f}   ({res[name].elapsed:5.1f}s)")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, (name, r) in enumerate(res.items()):
        x = np.arange(1, r.T + 1)
        ls = "-" if "full" in name else "--"
        ax.plot(x, r.mean_regret(), label=name, color=viz.PALETTE[i], ls=ls)
        lo, hi = r.regret_band(0.9)
        ax.fill_between(x, lo, hi, color=viz.PALETTE[i], alpha=0.08, lw=0)
    ax.set_title("What the policy is allowed to see, and how it acts", loc="left")
    ax.set_xlabel("round")
    ax.set_ylabel("cumulative regret")
    ax.legend()
    viz.savefig(fig, FIG / "sim_feedback_modes.png")
    return final_table(res, "feedback")


def exp_discount(n_seeds, n_jobs):
    print("\n[7/8] the price of forgetting")
    K, T = 4, 3000
    gammas = [1.0, 0.999, 0.995, 0.99, 0.98, 0.95, 0.9]
    stationary = GaussianEnv([0.5, 0.0, 0.0, 0.0], sigma=1.0)
    switching = RegimeSwitchingEnv(0.5 * np.eye(K), change_every=500, sigma=1.0)
    rows = []
    for g in gammas:
        for env_name, env in (("stationary", stationary), ("regime switching", switching)):
            r = cached(f"discount__{env_name}_gamma{g}__T{T}_s{n_seeds}", run_policy, env, partial(ts, K=K, discount=g), T=T,
                       n_seeds=n_seeds, feedback="full", mode="select", name=f"gamma={g}", n_jobs=n_jobs)
            m, se = r.final_regret()
            rows.append({"experiment": "discount", "environment": env_name, "discount": g,
                         "memory_rounds": np.inf if g == 1.0 else 1 / (1 - g), "final_regret": m, "se": se})
            print(f"  gamma={g:<6} {env_name:<17s} final regret {m:8.1f} +/- {se:5.1f}")
    df = pd.DataFrame(rows)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, env_name in enumerate(["stationary", "regime switching"]):
        d = df[df.environment == env_name]
        x = np.arange(len(gammas))
        ax.errorbar(x, d.final_regret, yerr=1.96 * d.se, label=env_name, color=viz.PALETTE[i], marker="o", ms=4, capsize=2)
    ax.set_xticks(np.arange(len(gammas)))
    ax.set_xticklabels([str(g) for g in gammas])
    ax.set_xlabel("discount factor gamma (memory = 1/(1-gamma) rounds)")
    ax.set_ylabel("final cumulative regret (3000 rounds)")
    ax.set_title("Forgetting is insurance: it costs when nothing changes, pays when things do", loc="left")
    ax.legend()
    viz.savefig(fig, FIG / "sim_discount_tradeoff.png")
    return df


def exp_correlated(n_seeds, n_jobs):
    print("\n[8/8] correlated arms: independent posteriors vs one joint posterior")
    T = 1500
    means = np.array([0.3, 0.3, 0.3, 0.0])
    rho = 0.95
    cov = np.eye(4)
    cov[0, 1] = cov[1, 0] = rho  # arms 0 and 1 are (almost) the same bet; arm 2 is as good but independent
    env = CorrelatedGaussianEnv(means, cov)
    factories = {
        "TS-NIG (independent posteriors)": partial(ts, K=4, n_samples=600),
        "TS-NIW (joint posterior)": partial(niw, K=4, n_samples=600),
        "Bayesian mean-variance (NIW, lambda=1)": partial(niw, K=4, allocation="mean_variance", risk_aversion=1.0),
        "Hedge(0.1)": partial(hedge, K=4, learning_rate=0.1),
    }
    res = run_many("correlated", env, factories, T, n_seeds, "full", "allocate", n_jobs)
    rows = []
    for name, r in res.items():
        sr = r.realised_sharpe(burn_in=200)
        rows.append({"experiment": "correlated", "policy": name, "final_regret": r.final_regret()[0], "se": r.final_regret()[1],
                     "realised_sharpe_per_round": float(sr.mean()), "realised_sharpe_se": float(sr.std(ddof=1) / np.sqrt(sr.size)),
                     "seconds": r.elapsed})
        print(f"  {name:<36s} realised Sharpe/round {sr.mean():.4f} +/- {sr.std(ddof=1) / np.sqrt(sr.size):.4f}")
    # average allocation in the last 500 rounds, averaged over traced seeds
    weights = {}
    n_trace = max(5, n_seeds // 5)
    for name, f in factories.items():
        ws = [trace_policy(env, f(sd), T=T, seed=sd, feedback="full", mode="allocate", snapshot_every=T)["weights"][-500:].mean(axis=0)
              for sd in range(n_trace)]
        weights[name] = np.mean(ws, axis=0)
    wtab = pd.DataFrame(weights, index=["twin A (rho=0.95 with B)", "twin B", "independent, equally good", "bad arm"]).T
    wtab.index.name = "policy"
    wtab.to_csv(TAB / "sim_correlated_weights.csv")
    print(wtab.round(3).to_string())
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    x = np.arange(4)
    width = 0.2
    for i, (name, w) in enumerate(weights.items()):
        ax.bar(x + (i - 1.5) * width, w, width, label=name, color=viz.PALETTE[i])
    ax.set_xticks(x)
    ax.set_xticklabels(wtab.columns, fontsize=8.5)
    ax.set_ylabel("average capital (last 500 rounds)")
    ax.set_title("Two arms that make the same bet: who gets the capital?", loc="left")
    ax.legend(fontsize=8)
    viz.savefig(fig, FIG / "sim_correlated_weights.png")
    return pd.DataFrame(rows)


EXPERIMENTS = {
    "stationary": exp_stationary,
    "posteriors": exp_posteriors,
    "low_snr": exp_low_snr,
    "regime": exp_regime,
    "heavy_tails": exp_heavy_tails,
    "feedback": exp_feedback,
    "discount": exp_discount,
    "correlated": exp_correlated,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=100, help="number of random seeds per policy")
    ap.add_argument("--jobs", type=int, default=2, help="worker processes")
    ap.add_argument("--quick", action="store_true", help="fast smoke version (fewer seeds)")
    ap.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), help="run a subset of experiments")
    ap.add_argument("--no-cache", action="store_true", help="ignore cached results in reports/cache")
    args = ap.parse_args(argv)
    global USE_CACHE
    USE_CACHE = not args.no_cache
    n_seeds = max(4, args.seeds // 10) if args.quick else args.seeds
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    viz.set_style()
    t0 = time.perf_counter()
    tables = []
    for name, fn in EXPERIMENTS.items():
        if args.only and name not in args.only:
            continue
        tables.append(fn(n_seeds, args.jobs))
    out = pd.concat(tables, ignore_index=True)
    csv = TAB / "simulation_results.csv"
    if args.only and csv.exists():
        # a partial re-run must not wipe the other experiments' rows
        old = pd.read_csv(csv)
        rerun = set(args.only)
        old = old[~old["experiment"].astype(str).str.split("/").str[0].isin(rerun)]
        out = pd.concat([old, out], ignore_index=True)
    out.to_csv(csv, index=False)
    with open(TAB / "simulation_results.json", "w") as fh:
        json.dump(json.loads(out.to_json(orient="records")), fh, indent=1)
    print(f"\ndone in {time.perf_counter() - t0:.0f}s -> {TAB / 'simulation_results.csv'}")


if __name__ == "__main__":
    main()
