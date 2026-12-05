#!/usr/bin/env python3
"""Turn the result tables into LaTeX macros and tables for the guide.

Reads ``reports/tables/backtest_results.json`` and ``simulation_results.csv``
and writes ``docs/thesis/numbers.tex`` (macros such as ``\\tsSharpe``) plus one
``docs/thesis/tables/*.tex`` file per table, so the guide's prose and tables can
never drift away from the scripts' output.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "reports" / "tables"
OUT = ROOT / "docs" / "thesis"
OUT_TABLES = OUT / "tables"


def tex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#").replace("$", r"\$"))


def macro_name(s: str) -> str:
    """LaTeX macro names may only contain letters."""
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
              "8": "Eight", "9": "Nine"}
    s = re.sub(r"[^A-Za-z0-9]", " ", s)
    parts = []
    for word in s.split():
        parts.append("".join(digits.get(ch, ch) for ch in word).capitalize() if word.islower() else
                     "".join(digits.get(ch, ch) for ch in word))
    return "".join(parts)


def policy_key(name: str) -> str:
    """Short macro key for a policy display name (shared by every results table)."""
    rules = [
        ("TS-NIG discount", "ts"), ("TS-NIG (no", "tsNoForget"), ("TS-NIG window", "tsWindow"), ("TS-BOCPD", "bocpd"),
        ("TS-NIW joint posterior (no", "niw"), ("TS-NIW joint posterior (", "niwDisc"), ("Bayesian mean-variance", "bmv"),
        ("Hedge discounted", "hedgeDisc"), ("Hedge", "hedge"), ("EXP3", "expThree"), ("Plug-in", "plugin"),
        ("Follow", "ftl"), ("Equal", "ew"), ("Oracle", "oracle"), ("S&P", "spx"), ("Walk-forward", "wf"),
    ]
    for prefix, key in rules:
        if name.startswith(prefix):
            return key
    return macro_name(name)


def cap(key: str) -> str:
    return key[0].upper() + key[1:]


def short_policy(name: str) -> str:
    """Shorter display names for tables."""
    name = re.sub(r"^Oracle: best arm in hindsight", "Oracle", name)
    name = name.replace(" (index, ", " (").replace("Follow-the-leader", "FTL").replace("joint posterior", "joint")
    name = name.replace("Bayesian mean-variance (NIW, ", "Bayesian MV (").replace("Plug-in mean-variance", "Plug-in MV")
    name = name.replace("(exp. weights, eta=0.1)", "(eta=0.1)").replace("(bandit feedback, one arm a week)", "(bandit, 1 arm/wk)")
    return name


def fmt(v, kind="num", digits=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if kind == "pct":
        return f"{100 * v:.{digits}f}\\%"
    if kind == "int":
        return f"{int(round(v))}"
    return f"{v:.{digits}f}"


def booktabs(df: pd.DataFrame, caption: str, label: str, fmts: dict | None = None, default_digits: int = 2,
             index_name: str = "", size: str = r"\small") -> str:
    fmts = fmts or {}
    cols = [index_name] + [str(c) for c in df.columns]  # callers pass LaTeX-safe column names
    align = "l" + "r" * len(df.columns)
    lines = [r"\begin{table}[H]", r"\centering" + size, f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}", r"\toprule",
             " & ".join(f"\\textbf{{{c}}}" for c in cols) + r" \\", r"\midrule"]
    for idx, row in df.iterrows():
        cells = [tex_escape(idx)]
        for c, v in row.items():
            if isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, bool):
                kind, digits = fmts.get(c, ("num", default_digits))
                cells.append(fmt(float(v), kind, digits))
            else:
                cells.append(tex_escape(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    macros: dict[str, str] = {}

    # ------------------------------------------------------------ backtest
    bt = json.loads((TAB / "backtest_results.json").read_text())
    cfg, data = bt["config"], bt["data"]
    macros["costBps"] = fmt(cfg["cost_bps"], "int")
    macros["targetVol"] = fmt(cfg["target_vol"], "pct", 0)
    macros["rebalanceDays"] = fmt(cfg["rebalance_every"], "int")
    macros["memoryWeeks"] = fmt(cfg["memory"], "int")
    macros["nSeeds"] = fmt(cfg["seeds"], "int")
    macros["dataStart"] = data["start"]
    macros["dataEnd"] = data["end"]
    macros["banditStart"] = data["bandit_start"]
    macros["bestArm"] = tex_escape(bt["best_arm"])
    macros["headlinePolicy"] = tex_escape(bt["headline"])

    arm_keys = {"Buy&Hold": "BH", "TSMOM(252)": "TSMOM", "XSMOM(252)": "XSMOM", "Reversal(5)": "REV",
                "MA(50/200)": "MA", "RiskParity(63)": "RP"}
    for arm, stats in bt["arms"].items():
        key = arm_keys.get(arm, macro_name(arm))
        macros[f"arm{key}Sharpe"] = fmt(stats["Sharpe"])
        macros[f"arm{key}CAGR"] = fmt(stats["CAGR"], "pct", 1)
        macros[f"arm{key}MaxDD"] = fmt(stats["MaxDD"], "pct", 0)
        macros[f"arm{key}Turnover"] = fmt(stats["Turnover/yr"], "num", 1)
        macros[f"arm{key}Vol"] = fmt(stats["Vol"], "pct", 1)

    pol_keys = {name: policy_key(name) for name in bt["policies"]}
    for name, stats in bt["policies"].items():
        key = pol_keys[name]
        macros[f"{key}Sharpe"] = fmt(stats["Sharpe"])
        macros[f"{key}SharpeSd"] = fmt(stats.get("Sharpe sd (seeds)", float("nan")), "num", 3)
        macros[f"{key}CAGR"] = fmt(stats["CAGR"], "pct", 1)
        macros[f"{key}Vol"] = fmt(stats["Vol"], "pct", 1)
        macros[f"{key}MaxDD"] = fmt(stats["MaxDD"], "pct", 0)
        macros[f"{key}Turnover"] = fmt(stats.get("Turnover/yr", float("nan")), "num", 1)
        macros[f"{key}PSR"] = fmt(stats.get("PSR vs EW", float("nan")), "pct", 0)
        macros[f"{key}Name"] = tex_escape(name)

    sens = bt["sensitivity"]
    du = pd.DataFrame(sens["discount_utility"]).T
    du.columns = [c.replace("_", "-") for c in du.columns]
    macros["gridBest"] = fmt(du.to_numpy().max())
    macros["gridWorst"] = fmt(du.to_numpy().min())
    costs = pd.DataFrame(sens["costs"]).T
    costs.index = [f"{float(c):.0f} bps" for c in costs.index]
    macros["costZeroTS"] = fmt(costs.iloc[0, 0])
    macros["costMaxTS"] = fmt(costs.iloc[-1, 0])
    macros["costMaxBps"] = costs.index[-1]
    macros["costZeroEW"] = fmt(costs.iloc[0]["Equal weight"])
    macros["costMaxEW"] = fmt(costs.iloc[-1]["Equal weight"])
    ff = pd.DataFrame(sens["frequency_feedback"]).T

    # tables
    arms = pd.read_csv(TAB / "arms_summary.csv", index_col=0)
    arms_tab = arms[["CAGR", "Vol", "Sharpe", "MaxDD", "Hit rate", "Turnover/yr"]].copy()
    tex = booktabs(arms_tab, f"The six arms from {data['bandit_start']} to {data['end']}, net of {cfg['cost_bps']:.0f} bps costs, "
                   f"volatility-targeted to {100 * cfg['target_vol']:.0f}\\%.", "tab:arms-summary",
                   fmts={"CAGR": ("pct", 1), "Vol": ("pct", 1), "MaxDD": ("pct", 0), "Hit rate": ("pct", 0),
                         "Turnover/yr": ("num", 1)}, index_name="Arm")
    (OUT_TABLES / "arms_summary.tex").write_text(tex)

    byp = pd.read_csv(TAB / "arms_sharpe_by_period.csv", index_col=0)
    (OUT_TABLES / "arms_sharpe_by_period.tex").write_text(
        booktabs(byp, "Annualised Sharpe ratio of each arm by five-year block.", "tab:arms-by-period", index_name="Arm"))

    pol = pd.read_csv(TAB / "policies_summary.csv", index_col=0)
    pol_tab = pol[["CAGR", "Vol", "Sharpe", "Sharpe sd (seeds)", "MaxDD", "Turnover/yr", "PSR vs EW"]].copy()
    pol_tab.index = [short_policy(i) for i in pol_tab.index]
    pol_tab.columns = ["CAGR", "Vol", "Sharpe", "Sharpe sd", "MaxDD", "Turnover/yr", "PSR vs EW"]
    (OUT_TABLES / "policies_summary.tex").write_text(
        booktabs(pol_tab, f"Policies from {data['bandit_start']} to {data['end']}: mean over {cfg['seeds']} seeds for the "
                 "stochastic policies (Sharpe sd = dispersion across seeds). PSR vs EW is the probabilistic Sharpe "
                 "ratio against the equal-weight benchmark.", "tab:policies",
                 fmts={"CAGR": ("pct", 1), "Vol": ("pct", 1), "MaxDD": ("pct", 0), "Turnover/yr": ("num", 1),
                       "PSR vs EW": ("pct", 0), "Sharpe sd": ("num", 3)}, index_name="Policy", size=r"\footnotesize"))

    (OUT_TABLES / "sensitivity_discount_utility.tex").write_text(
        booktabs(du, "Sharpe ratio of \\texttt{NIGThompson} by forgetting factor and utility (mean of seeds).",
                 "tab:sens-du", index_name="Discount"))
    (OUT_TABLES / "sensitivity_frequency_feedback.tex").write_text(
        booktabs(ff, "Sharpe ratio by decision frequency and feedback mode (mean of seeds).", "tab:sens-ff",
                 index_name="Rebalance"))
    (OUT_TABLES / "sensitivity_costs.tex").write_text(
        booktabs(costs, "Sharpe ratio vs one-way transaction cost.", "tab:sens-costs", index_name="Cost"))

    # ----------------------------------------------------------- simulations
    sim = pd.read_csv(TAB / "simulation_results.csv")
    exp_titles = {
        "stationary": ("Stationary Gaussian arms, bandit feedback, 2000 rounds.", "tab:sim-stationary"),
        "regime": ("Best arm rotates every 500 rounds, full information, 3000 rounds.", "tab:sim-regime"),
        "heavy_tails/Gaussian noise": ("Heavy tails experiment, Gaussian noise.", "tab:sim-ht-gauss"),
        "heavy_tails/Student-t(3) noise": ("Heavy tails experiment, Student-t(3) noise.", "tab:sim-ht-t"),
        "feedback": ("Feedback and acting modes, stationary arms, 2000 rounds.", "tab:sim-feedback"),
    }
    for exp, (caption, label) in exp_titles.items():
        d = sim[sim.experiment == exp].set_index("policy")[["final_regret", "se", "best_arm_share_last10pct"]].copy()
        d.columns = ["Final regret", "Std. error", "Best-arm share (last 10\\%)"]
        slug = re.sub(r"[^a-z]+", "_", exp.lower()).strip("_")
        (OUT_TABLES / f"sim_{slug}.tex").write_text(booktabs(d, caption, label, index_name="Policy",
                                                              fmts={"Best-arm share (last 10\\%)": ("pct", 0)}, default_digits=1))
        for pname, row in d.iterrows():
            macros[f"sim{macro_name(exp)}{macro_name(pname)}"] = fmt(row["Final regret"], "num", 1)

    low = sim[sim.experiment == "low_snr"].set_index("policy")[["years_to_50pct", "years_to_90pct", "share_after_5y", "share_after_20y"]]
    low.columns = ["Years to 50\\%", "Years to 90\\%", "Share after 5y", "Share after 20y"]
    (OUT_TABLES / "sim_low_snr.tex").write_text(
        booktabs(low, "Low signal-to-noise experiment: daily rewards (1\\% volatility), full information, probability "
                 "matching, 20 years. ``Share'' is the capital on the best arm; ``--'' means the level was never reached.",
                 "tab:sim-low-snr", index_name="Arms", fmts={"Share after 5y": ("pct", 0), "Share after 20y": ("pct", 0),
                                                              "Years to 50\\%": ("num", 1), "Years to 90\\%": ("num", 1)}))
    for pname, row in low.iterrows():
        macros[f"simLowSnr{macro_name(pname)}YearsFifty"] = fmt(row["Years to 50\\%"], "num", 1)
        macros[f"simLowSnr{macro_name(pname)}ShareTwenty"] = fmt(row["Share after 20y"], "pct", 0)

    disc = sim[sim.experiment == "discount"].pivot(index="discount", columns="environment", values="final_regret").sort_index(ascending=False)
    disc.index = [f"{g:g}" for g in disc.index]
    (OUT_TABLES / "sim_discount.tex").write_text(
        booktabs(disc, "Final regret after 3000 rounds by forgetting factor, on a stationary problem and on one whose best "
                 "arm rotates every 500 rounds.", "tab:sim-discount", index_name="$\\gamma$", default_digits=1))
    sw = disc["regime switching"]
    macros["discountBestGamma"] = sw.idxmin()
    macros["discountBestRegret"] = fmt(sw.min(), "num", 0)
    macros["discountStationaryOne"] = fmt(disc.loc["1", "stationary"], "num", 1)
    macros["discountStationaryBest"] = fmt(disc.loc[sw.idxmin(), "stationary"], "num", 1)

    # ------------------------------------------------------------- validation
    val = bt.get("validation")
    if val:
        boot = pd.DataFrame(val["bootstrap"]).T
        for name, row in boot.iterrows():
            k = cap(policy_key(name))
            macros[f"valBoot{k}Low"] = fmt(row["CI low"])
            macros[f"valBoot{k}High"] = fmt(row["CI high"])
            macros[f"valBoot{k}Sd"] = fmt(row["Bootstrap sd"])
        boot_tab = boot[["Sharpe", "CI low", "CI high", "Bootstrap sd"]].copy()
        boot_tab.index = [short_policy(i) for i in boot_tab.index]
        (OUT_TABLES / "validation_bootstrap.tex").write_text(
            booktabs(boot_tab, f"Annualised Sharpe ratio of each policy with its 95\\% stationary block-bootstrap interval "
                     f"({val['n_boot']} paired resamples, mean block 21 days).", "tab:val-boot", index_name="Policy",
                     size=r"\footnotesize"))
        diff = pd.DataFrame(val["difference_vs_ew"]).T
        for name, row in diff.iterrows():
            k = cap(policy_key(name))
            macros[f"valDiff{k}"] = fmt(row["difference"], "num", 2)
            macros[f"valDiff{k}Low"] = fmt(row["CI low"])
            macros[f"valDiff{k}High"] = fmt(row["CI high"])
            macros[f"valDiff{k}P"] = fmt(row["p_value"], "num", 3)
        diff_tab = diff[["difference", "CI low", "CI high", "se", "p_value"]].copy()
        diff_tab.columns = ["Difference", "CI low", "CI high", "Std. error", "p-value"]
        diff_tab.index = [short_policy(i) for i in diff_tab.index]
        (OUT_TABLES / "validation_difference.tex").write_text(
            booktabs(diff_tab, "Paired block-bootstrap of the Sharpe-ratio difference between each policy and equal weight "
                     "(one-sided p-value for `no improvement').", "tab:val-diff", index_name="Policy minus equal weight",
                     fmts={"p-value": ("num", 3)}, size=r"\footnotesize"))
        dsr = val["deflated_sharpe"]
        macros["dsrTrials"] = fmt(dsr["n_trials"], "int")
        macros["dsrTrialSd"] = fmt(dsr["trial_sd_annual"], "num", 3)
        macros["dsrExpectedMax"] = fmt(dsr["expected_max_sharpe_annual"], "num", 3)
        v = dsr["deflated_sharpe_ratio"]
        macros["dsrValue"] = "above 99.9\\%" if v >= 0.9995 else fmt(v, "pct", 1)
        for label, key in (("yearly", "Year"), ("quarterly", "Quarter")):
            pl = val["placebo"][label]
            macros[f"placebo{key}Mean"] = fmt(pl["placebo_mean"])
            macros[f"placebo{key}Sd"] = fmt(pl["placebo_sd"], "num", 3)
            macros[f"placebo{key}Q"] = fmt(pl["placebo_q95"])
            macros[f"placebo{key}P"] = fmt(pl["p_value"], "num", 2)
            macros[f"placebo{key}N"] = fmt(pl["n_permutations"], "int")
        pl_tab = pd.DataFrame(val["placebo"]).T[["observed_sharpe", "benchmark_sharpe", "placebo_mean", "placebo_sd",
                                                   "placebo_q95", "p_value", "n_permutations"]]
        pl_tab.columns = ["Real", "Equal weight", "Placebo mean", "Placebo sd", "Placebo q95", "p-value", "Shuffles"]
        (OUT_TABLES / "validation_placebo.tex").write_text(
            booktabs(pl_tab, "Placebo test: Sharpe ratio of the headline policy on the real data and on data whose arm labels "
                     "were shuffled inside each block.", "tab:val-placebo", index_name="Shuffle block",
                     fmts={"p-value": ("num", 2), "Shuffles": ("int", 0), "Placebo sd": ("num", 3)}, size=r"\footnotesize"))
        wf = val["walk_forward"]
        macros["wfSharpe"] = fmt(wf["sharpe"])
        choices = wf["choices"]
        macros["wfChoicesOne"] = fmt(choices.get("gamma=1.0", 0), "int")
        macros["wfChoicesTotal"] = fmt(sum(v for k, v in choices.items() if not k.startswith("equal")), "int")
        macros["wfChoicesList"] = tex_escape(", ".join(f"{k}: {v}" for k, v in choices.items()))
        wf_tab = pd.DataFrame(wf["stats"]).T[["CAGR", "Vol", "Sharpe", "MaxDD"]]
        wf_tab.index = [short_policy(i) for i in wf_tab.index]
        (OUT_TABLES / "validation_walk_forward.tex").write_text(
            booktabs(wf_tab, "The walk-forward composite (forgetting factor chosen each year on previous years only) against "
                     "the fixed-parameter policies.", "tab:val-wf", index_name="Policy",
                     fmts={"CAGR": ("pct", 1), "Vol": ("pct", 1), "MaxDD": ("pct", 0)}))
        byp = pd.DataFrame(val["sharpe_by_period"]).T
        byp.index = [short_policy(i) for i in byp.index]
        (OUT_TABLES / "policies_sharpe_by_period.tex").write_text(
            booktabs(byp, "Annualised Sharpe ratio of the main policies by five-year block.", "tab:pol-by-period",
                     index_name="Policy", size=r"\scriptsize"))

    # ------------------------------------------------------------- robustness
    rb_path = TAB / "robustness_results.json"
    if rb_path.exists():
        rb = json.loads(rb_path.read_text())
        fa = rb["factor_etfs"]
        macros["rbFactorStart"] = fa["start"]
        macros["rbFactorEnd"] = fa["end"]
        macros["rbFactorBest"] = tex_escape(fa["best_arm"])
        for arm, st in fa["arms"].items():
            key = arm_keys.get(arm, macro_name(arm))
            macros[f"rbFactorArm{key}Sharpe"] = fmt(st["Sharpe"])
            macros[f"rbFactorArm{key}Turnover"] = fmt(st["Turnover/yr"], "num", 0)
        for name, st in fa["policies"].items():
            k = cap(policy_key(name))
            macros[f"rbFactor{k}Sharpe"] = fmt(st["Sharpe"])
            macros[f"rbFactor{k}Low"] = fmt(st.get("CI low", float("nan")))
            macros[f"rbFactor{k}High"] = fmt(st.get("CI high", float("nan")))
            macros[f"rbFactor{k}MaxDD"] = fmt(st["MaxDD"], "pct", 0)
        fa_arms = pd.DataFrame(fa["arms"]).T[["CAGR", "Vol", "Sharpe", "MaxDD", "Turnover/yr"]]
        (OUT_TABLES / "rb_factor_arms.tex").write_text(
            booktabs(fa_arms, f"Factor-ETF universe, {fa['start']} to {fa['end']}: the six arms.", "tab:rb-factor-arms",
                     index_name="Arm", fmts={"CAGR": ("pct", 1), "Vol": ("pct", 1), "MaxDD": ("pct", 0), "Turnover/yr": ("num", 1)}))
        fa_pol = pd.DataFrame(fa["policies"]).T[["CAGR", "Sharpe", "CI low", "CI high", "MaxDD", "Turnover/yr"]]
        fa_pol.index = [short_policy(i) for i in fa_pol.index]
        (OUT_TABLES / "rb_factor_policies.tex").write_text(
            booktabs(fa_pol, "Factor-ETF universe: the policies, with 95\\% block-bootstrap intervals for the Sharpe ratio.",
                     "tab:rb-factor-policies", index_name="Policy",
                     fmts={"CAGR": ("pct", 1), "MaxDD": ("pct", 0), "Turnover/yr": ("num", 1)}, size=r"\footnotesize"))
        mc = rb["monte_carlo"]
        macros["mcMarkets"] = fmt(mc["n_markets"], "int")
        macros["mcYears"] = fmt(mc["n_years"], "int")
        for name, st in mc["summary"].items():
            k = cap(policy_key(name))
            macros[f"mc{k}Mean"] = fmt(st["Sharpe mean"])
            macros[f"mc{k}Median"] = fmt(st["Sharpe median"])
            macros[f"mc{k}VsEW"] = fmt(st["vs EW mean"])
            macros[f"mc{k}VsEWLow"] = fmt(st["vs EW CI low"])
            macros[f"mc{k}VsEWHigh"] = fmt(st["vs EW CI high"])
            macros[f"mc{k}WinEW"] = fmt(st["win rate vs EW"], "pct", 0)
            macros[f"mc{k}WinNF"] = fmt(st["win rate vs no-forgetting"], "pct", 0)
        mc_tab = pd.DataFrame(mc["summary"]).T[["Sharpe mean", "Sharpe median", "vs EW mean",
                                                 "vs EW CI low", "vs EW CI high", "win rate vs EW", "win rate vs no-forgetting"]]
        mc_tab.columns = ["mean", "median", "vs EW", "CI low", "CI high", "win vs EW", "win vs no-forget"]
        mc_tab.index = [short_policy(i) for i in mc_tab.index]
        (OUT_TABLES / "rb_mc_summary.tex").write_text(
            booktabs(mc_tab, f"Monte-Carlo over {mc['n_markets']} synthetic regime-switching markets of {mc['n_years']} years: "
                     "distribution of the annualised Sharpe ratio per policy, paired difference against equal weight with a "
                     "95\\% bootstrap interval across markets, and win rates.", "tab:rb-mc", index_name="Policy",
                     fmts={"win vs EW": ("pct", 0), "win vs no-forget": ("pct", 0)}, size=r"\scriptsize"))
        reg = pd.DataFrame(mc["by_regime"]).T
        reg.index = [short_policy(i) for i in reg.index]
        (OUT_TABLES / "rb_mc_by_regime.tex").write_text(
            booktabs(reg, "Synthetic markets: Sharpe ratio of each policy inside each regime, pooled across markets.",
                     "tab:rb-mc-regime", index_name="Policy", size=r"\footnotesize"))
        des = pd.DataFrame(mc["design"]).T
        des = des.T if "bull" in des.index else des
        (OUT_TABLES / "rb_mc_design.tex").write_text(
            booktabs(des, "Which arm each synthetic regime favours: Sharpe ratio of the arms in single-regime markets.",
                     "tab:rb-mc-design", index_name="Arm"))

    # ------------------------------------------------- correlated-arms experiment
    corr = sim[sim.experiment == "correlated"]
    if len(corr):
        for _, row in corr.iterrows():
            macros[f"simCorrelated{macro_name(row['policy'])}Sharpe"] = fmt(row["realised_sharpe_per_round"], "num", 3)
            macros[f"simCorrelated{macro_name(row['policy'])}SharpeSe"] = fmt(row["realised_sharpe_se"], "num", 3)
        c = corr.set_index("policy")[["final_regret", "se", "realised_sharpe_per_round", "realised_sharpe_se"]]
        c.columns = ["Final regret", "Std. error", "Realised Sharpe / round", "Std. error "]
        (OUT_TABLES / "sim_correlated.tex").write_text(
            booktabs(c, "Correlated arms (two twins with $\\rho = 0.95$, one independent equally good arm, one bad arm): "
                     "regret and the realised per-round Sharpe ratio of the allocation.", "tab:sim-correlated", index_name="Policy",
                     fmts={"Realised Sharpe / round": ("num", 3), "Std. error ": ("num", 3)}, default_digits=1,
                     size=r"\footnotesize"))
        wpath = TAB / "sim_correlated_weights.csv"
        if wpath.exists():
            w = pd.read_csv(wpath, index_col=0)
            w.columns = [c.replace("rho=0.95", "$\\rho = 0.95$") for c in w.columns]
            (OUT_TABLES / "sim_correlated_weights.tex").write_text(
                booktabs(w, "Correlated arms: average capital per arm in the last 500 rounds (mean over seeds).",
                         "tab:sim-correlated-weights", index_name="Policy", fmts={c: ("pct", 0) for c in w.columns},
                         size=r"\scriptsize"))
            for pname, row in w.iterrows():
                macros[f"simCorrelated{macro_name(pname)}Twins"] = fmt(row.iloc[0] + row.iloc[1], "pct", 0)
                macros[f"simCorrelated{macro_name(pname)}Lone"] = fmt(row.iloc[2], "pct", 0)

    # ------------------------------------------------------------------ misc
    import subprocess
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT, capture_output=True, text=True, timeout=120)
        m = re.search(r"(\d+) tests? collected", out.stdout)
        if m:
            macros["numTests"] = m.group(1)
        else:  # newer pytest prints one "file: count" line per module
            counts = [int(c) for c in re.findall(r"^tests/\S+:\s+(\d+)$", out.stdout, flags=re.M)]
            macros["numTests"] = str(sum(counts)) if counts else "100+"
    except Exception:  # pragma: no cover
        macros["numTests"] = "100+"

    # ---------------------------------------------------------------- write
    lines = ["% generated by scripts/make_guide_numbers.py - do not edit by hand"]
    for k, v in sorted(macros.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(macros)} macros to {OUT / 'numbers.tex'} and {len(list(OUT_TABLES.glob('*.tex')))} tables")


if __name__ == "__main__":
    sys.exit(main())
