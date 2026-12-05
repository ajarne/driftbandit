"""driftbandit - Bayesian Allocation under Drift.

A small, readable library for allocating capital across trading strategies
with Bayesian multi-armed bandits, plus the tooling to study how those
bandits behave when markets break the textbook assumptions (non-stationarity,
tiny signal-to-noise ratios, fat tails, transaction costs).

Package layout
--------------
``driftbandit.posteriors``   conjugate posteriors (Beta, Gaussian, Normal-Inverse-Gamma)
``driftbandit.policies``     bandit algorithms (Thompson sampling, UCB, BOCPD, baselines)
``driftbandit.allocation``   posterior samples -> capital weights
``driftbandit.strategies``   the trading strategies that play the role of arms
``driftbandit.backtest``     walk-forward engine and performance metrics
``driftbandit.synthetic``    synthetic reward environments for simulations
``driftbandit.simulation``   experiment runner (regret curves etc.)
``driftbandit.plotting``     figures used by the README and the guide
"""

from . import allocation, policies, posteriors
from .posteriors import NIGPrior, NIWPrior, NormalInverseGamma, NormalInverseWishart

__version__ = "0.2.0"

__all__ = ["allocation", "policies", "posteriors", "NIGPrior", "NIWPrior", "NormalInverseGamma", "NormalInverseWishart", "__version__"]
