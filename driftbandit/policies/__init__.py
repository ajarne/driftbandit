"""Bandit policies: Thompson sampling, UCB variants, change-point models, online-learning and classical baselines."""

from .base import Policy, one_hot
from .baselines import (
    EpsilonGreedy,
    EqualWeight,
    FixedArm,
    FollowTheLeader,
    Oracle,
    PlugInMeanVariance,
    RandomPolicy,
)
from .changepoint import BOCPDThompson, RunLengthNIG
from .online import Exp3, Hedge
from .thompson import BetaBernoulliThompson, GaussianThompson, NIGThompson, NIWThompson
from .ucb import UCB1, BayesUCB, DiscountedUCB, SlidingWindowUCB

__all__ = [
    "Policy",
    "one_hot",
    "BetaBernoulliThompson",
    "GaussianThompson",
    "NIGThompson",
    "NIWThompson",
    "BOCPDThompson",
    "RunLengthNIG",
    "UCB1",
    "DiscountedUCB",
    "SlidingWindowUCB",
    "BayesUCB",
    "Hedge",
    "Exp3",
    "EpsilonGreedy",
    "RandomPolicy",
    "FixedArm",
    "EqualWeight",
    "FollowTheLeader",
    "Oracle",
    "PlugInMeanVariance",
]
