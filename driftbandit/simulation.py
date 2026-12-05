"""Experiment runner for synthetic bandit environments.

The central quantity is the cumulative **pseudo-regret**

    R_T = sum_{t<T} ( max_k mu_k(t) - sum_k w_k(t) mu_k(t) ),

the expected reward given up by the policy's allocation ``w(t)`` relative to
always holding the best arm.  Using the *true* means (rather than realised
rewards) removes the noise of the draws and makes regret comparable across
seeds.  A policy that learns has sub-linear regret: the curve flattens.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .policies.base import Policy, one_hot
from .synthetic import BanditEnv

__all__ = ["SimulationResult", "run_policy", "trace_policy", "compare_policies"]

PolicyFactory = Callable[[int], Policy]  # seed -> policy


@dataclass
class SimulationResult:
    """Outcome of running one policy on one environment over many seeds."""

    name: str
    regret: np.ndarray  # (n_seeds, T) cumulative pseudo-regret
    weight_on_best: np.ndarray  # (n_seeds, T) capital on the best arm
    elapsed: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    realised: np.ndarray | None = None  # (n_seeds, T) realised reward of the allocation, w_t . x_t

    @property
    def T(self) -> int:
        return self.regret.shape[1]

    @property
    def n_seeds(self) -> int:
        return self.regret.shape[0]

    def mean_regret(self) -> np.ndarray:
        return self.regret.mean(axis=0)

    def regret_band(self, level: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        lo = (1.0 - level) / 2.0
        return np.quantile(self.regret, lo, axis=0), np.quantile(self.regret, 1.0 - lo, axis=0)

    def regret_sem(self) -> np.ndarray:
        return self.regret.std(axis=0, ddof=1) / np.sqrt(self.n_seeds)

    def final_regret(self) -> tuple[float, float]:
        """Mean and standard error of the final cumulative regret."""
        last = self.regret[:, -1]
        return float(last.mean()), float(last.std(ddof=1) / np.sqrt(last.size))

    def best_arm_rate(self) -> np.ndarray:
        """Average capital on the best arm at each round."""
        return self.weight_on_best.mean(axis=0)

    def realised_sharpe(self, burn_in: int = 0) -> np.ndarray:
        """Per-seed Sharpe ratio (mean / sd, per round) of the realised allocation reward."""
        if self.realised is None:
            raise ValueError("realised rewards were not recorded")
        x = self.realised[:, burn_in:]
        return x.mean(axis=1) / x.std(axis=1, ddof=1)


def _run_one_seed(
    env: BanditEnv,
    factory: PolicyFactory,
    T: int,
    seed: int,
    feedback: str,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(10_000 + seed)
    policy = factory(seed)
    K = env.n_arms
    regret = np.empty(T)
    w_best = np.empty(T)
    realised = np.empty(T)
    cum = 0.0
    for t in range(T):
        mu = env.means(t)
        if mode == "select":
            arm = policy.select()
            w = one_hot(arm, K)
        elif mode == "allocate":
            w = policy.weights()
        else:
            raise ValueError("mode must be 'select' or 'allocate'")
        rewards = env.draw(t, rng)
        cum += float(mu.max() - w @ mu)
        regret[t] = cum
        w_best[t] = w[int(np.argmax(mu))]
        realised[t] = float(w @ rewards)
        if feedback == "full":
            policy.update_all(rewards)
        elif feedback == "bandit":
            if mode == "select":
                policy.update(arm, rewards[arm])
            else:
                observed = np.flatnonzero(w > 1e-9)
                policy.update_many(observed, rewards[observed])
        else:
            raise ValueError("feedback must be 'full' or 'bandit'")
    return regret, w_best, realised


def run_policy(
    env: BanditEnv,
    factory: PolicyFactory,
    T: int,
    n_seeds: int = 50,
    feedback: str = "bandit",
    mode: str = "select",
    name: str | None = None,
    n_jobs: int = 1,
) -> SimulationResult:
    """Run ``factory(seed)`` on ``env`` for ``T`` rounds and ``n_seeds`` seeds.

    Parameters
    ----------
    feedback:
        ``"bandit"`` - only pulled / funded arms are observed;
        ``"full"`` - every arm's reward is observed each round.
    mode:
        ``"select"`` - one arm per round (``policy.select()``);
        ``"allocate"`` - a weight vector per round (``policy.weights()``).
    n_jobs:
        Number of worker processes (seeds are independent).
    """
    t0 = time.perf_counter()
    args = [(env, factory, T, s, feedback, mode) for s in range(n_seeds)]
    if n_jobs > 1 and n_seeds > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            outs = list(ex.map(_run_one_seed_star, args, chunksize=max(1, n_seeds // (4 * n_jobs))))
    else:
        outs = [_run_one_seed(*a) for a in args]
    regret = np.vstack([o[0] for o in outs])
    w_best = np.vstack([o[1] for o in outs])
    realised = np.vstack([o[2] for o in outs])
    if name is None:
        name = factory(0).name
    return SimulationResult(
        name=name,
        regret=regret,
        weight_on_best=w_best,
        elapsed=time.perf_counter() - t0,
        meta={"feedback": feedback, "mode": mode, "T": T, "n_seeds": n_seeds},
        realised=realised,
    )


def _run_one_seed_star(args):
    return _run_one_seed(*args)


def compare_policies(
    env: BanditEnv,
    factories: dict[str, PolicyFactory],
    T: int,
    n_seeds: int = 50,
    feedback: str = "bandit",
    mode: str = "select",
    n_jobs: int = 1,
    verbose: bool = True,
) -> dict[str, SimulationResult]:
    """Run several policies on the same environment and seeds."""
    out: dict[str, SimulationResult] = {}
    for name, factory in factories.items():
        res = run_policy(env, factory, T, n_seeds, feedback=feedback, mode=mode, name=name, n_jobs=n_jobs)
        out[name] = res
        if verbose:
            m, se = res.final_regret()
            print(f"  {name:<28s} final regret {m:10.3f} +/- {se:7.3f}   ({res.elapsed:5.1f}s)")
    return out


def trace_policy(
    env: BanditEnv,
    policy: Policy,
    T: int,
    seed: int = 0,
    feedback: str = "bandit",
    mode: str = "select",
    snapshot_every: int = 1,
) -> dict[str, Any]:
    """Run a single policy once and record its beliefs over time (for plots)."""
    rng = np.random.default_rng(10_000 + seed)
    K = env.n_arms
    chosen = np.empty(T, dtype=int)
    weights = np.empty((T, K))
    rewards_all = np.empty((T, K))
    snaps: list[dict[str, Any]] = []
    snap_t: list[int] = []
    for t in range(T):
        if mode == "select":
            arm = policy.select()
            w = one_hot(arm, K)
        else:
            w = policy.weights()
            arm = int(np.argmax(w))
        r = env.draw(t, rng)
        chosen[t] = arm
        weights[t] = w
        rewards_all[t] = r
        if feedback == "full":
            policy.update_all(r)
        elif mode == "select":
            policy.update(arm, r[arm])
        else:
            observed = np.flatnonzero(w > 1e-9)
            policy.update_many(observed, r[observed])
        if (t + 1) % snapshot_every == 0:
            snaps.append(policy.snapshot())
            snap_t.append(t + 1)
    return {
        "chosen": chosen,
        "weights": weights,
        "rewards": rewards_all,
        "snapshots": snaps,
        "snapshot_rounds": np.array(snap_t),
        "true_means": np.vstack([env.means(t) for t in range(T)]),
    }
