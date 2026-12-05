"""Walk-forward backtesting and performance metrics."""

from . import metrics, stats
from .engine import ArmPanel, BanditRun, build_arms, period_reward, position_returns, run_bandit, vol_target
from .metrics import (
    annualised_return,
    annualised_vol,
    calmar,
    drawdown_series,
    hit_rate,
    max_drawdown,
    probabilistic_sharpe_ratio,
    realised_regret,
    rolling_sharpe,
    sharpe,
    sortino,
    summary,
)
from .stats import (
    bootstrap_sharpe,
    bootstrap_sharpe_difference,
    deflated_sharpe_ratio,
    permute_arm_labels,
    placebo_test,
    sharpe_by_period,
    walk_forward_select,
)

__all__ = [
    "metrics",
    "stats",
    "bootstrap_sharpe",
    "bootstrap_sharpe_difference",
    "deflated_sharpe_ratio",
    "permute_arm_labels",
    "placebo_test",
    "sharpe_by_period",
    "walk_forward_select",
    "ArmPanel",
    "BanditRun",
    "build_arms",
    "period_reward",
    "position_returns",
    "run_bandit",
    "vol_target",
    "annualised_return",
    "annualised_vol",
    "calmar",
    "drawdown_series",
    "hit_rate",
    "max_drawdown",
    "probabilistic_sharpe_ratio",
    "realised_regret",
    "rolling_sharpe",
    "sharpe",
    "sortino",
    "summary",
]
