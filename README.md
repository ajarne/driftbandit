# DriftBandit: when should an allocator forget?

Suppose six strategies give you a weekly return. Should you keep an equal allocation, put more capital behind the strongest history, or discount old observations because the market changes? This research project compares those choices using Bayesian bandits, common baselines and walk-forward evaluation.

In the [saved historical comparison](results/policy-summary.csv), the undiscounted Thompson sampler had a Sharpe of about **1.02**, the discounted variant **0.97**, and equal weighting **0.83**. Forgetting more was not automatically better. These are sample results on a small, survivorship-biased universe of US stocks, not evidence of live returns.

```sh
python -m pip install -e '.[dev]'
python example.py
python -m pytest
```

The example is deliberately synthetic: one of two arms becomes better halfway through. It compares an equal allocation with a Thompson sampler under the same reward draws and reports regret relative to knowing the better arm in advance. Key modules: [posteriors](driftbandit/posteriors.py), [allocation](driftbandit/allocation.py), [backtesting](driftbandit/backtest/engine.py). No raw exchange/vendor dataset is bundled.
