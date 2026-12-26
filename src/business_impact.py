"""Stage 5: translate retention effects into player counts and power/MDE notes.

用法（项目根目录）::

    .\\.venv\\Scripts\\python.exe src\\business_impact.py --json-out reports/tables/phase5_business_impact.json

所有换算都是基于观测效应的算术外推，不是对未来业务的承诺：
- 每 N 名新玩家的留存人数差 = 率差（比例，不是 pp 数值）× N；
- 差值方向沿用 `gate_40 − gate_30`；若写成「gate_30 相对 gate_40 多留住」，
  符号与置信区间上下界都要同时取反；
- MDE / power 用 statsmodels 两比例 z 检验功效函数（H0 pooled、H1 非 pooled
  方差），使用实际两组样本量与基线率；并用 Cohen's h 的 NormalIndPower 对照。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:  # package import
    from .load_data import CONTROL, ROOT, TREATMENT, load_data
    from .retention_tests import analyze_retention
except ImportError:  # direct execution
    from load_data import CONTROL, ROOT, TREATMENT, load_data
    from retention_tests import analyze_retention

from scipy.optimize import brentq
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import power_proportions_2indep


def players_per_population(pp: float, population: int = 100_000) -> float:
    """Convert percentage points to a count: pp/100 * population."""
    return float(pp / 100 * population)


def translate_retention(result: dict[str, Any], population: int = 100_000) -> dict[str, Any]:
    """Translate one outcome's observed difference and CIs into per-N players."""
    effect = result["effect"]
    wald = effect["ci_wald"]
    boot = result["bootstrap"]
    diff_pp = effect["diff_pp"]
    g30 = result["groups"][CONTROL]
    g40 = result["groups"][TREATMENT]
    # gate_30 advantage is the negative of the gate_40 - gate_30 difference.
    point_adv = -players_per_population(diff_pp, population)
    wald_lo = -players_per_population(wald["upper_pp"], population)
    wald_hi = -players_per_population(wald["lower_pp"], population)
    boot_lo = -players_per_population(boot["ci_high_pp"], population)
    boot_hi = -players_per_population(boot["ci_low_pp"], population)
    return {
        "population": int(population),
        "direction": "positive extra_retained = gate_30 retains more players than gate_40",
        "diff_pp_gate40_minus_gate30": float(diff_pp),
        "extra_retained_if_gate30_instead_of_gate40": {
            "point": point_adv,
            "ci95_wald": [wald_lo, wald_hi],
            "ci95_bootstrap": [boot_lo, boot_hi],
        },
        "gate40_minus_gate30_retained": {
            "point": players_per_population(diff_pp, population),
            "ci95_wald": [
                players_per_population(wald["lower_pp"], population),
                players_per_population(wald["upper_pp"], population),
            ],
            "ci95_bootstrap": [
                players_per_population(boot["ci_low_pp"], population),
                players_per_population(boot["ci_high_pp"], population),
            ],
        },
        "retained_players_per_population": {
            CONTROL: float(g30["rate"] * population),
            TREATMENT: float(g40["rate"] * population),
        },
        "relative_lift_gate40_vs_gate30_pct": float(effect["relative_lift_pct"]),
        "relative_extra_retained_gate30_vs_gate40_pct": float((g30["rate"] / g40["rate"] - 1) * 100),
        "bonferroni_significant": bool(result["bonferroni"]["reject_h0"]),
        "note": "arithmetic translation of the observed effect; CI only reflects sampling uncertainty, not external validity",
    }


def achieved_power(
    p_control: float,
    n_treatment: int,
    n_control: int,
    diff: float,
    alpha: float = 0.05,
) -> float:
    """Power for two-sided two-proportion z test at an assumed true difference."""
    nobs_ratio = n_control / n_treatment
    return float(
        power_proportions_2indep(
            diff,
            p_control,
            n_treatment,
            ratio=nobs_ratio,
            alpha=alpha,
            value=0,
            alternative="two-sided",
            return_results=False,
        )
    )


def minimum_detectable_effect(
    p_control: float,
    n_treatment: int,
    n_control: int,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, Any]:
    """MDE (negative direction: treatment lower) at target power, two-sided."""
    nobs_ratio = n_control / n_treatment

    def f(diff: float) -> float:
        return float(
            power_proportions_2indep(
                diff,
                p_control,
                n_treatment,
                ratio=nobs_ratio,
                alpha=alpha,
                value=0,
                alternative="two-sided",
                return_results=False,
            )
        ) - target_power

    # p1 = p_control + diff must stay in (0, 1); the observed direction is lower.
    root = brentq(f, -p_control + 1e-10, -1e-10)
    p_treatment = p_control + root
    # Cross-check via Cohen's h with NormalIndPower (equal n = average of arms).
    h_mde = float(
        NormalIndPower().solve_power(
            effect_size=None,
            nobs1=(n_treatment + n_control) / 2,
            alpha=alpha,
            power=target_power,
            ratio=1.0,
            alternative="two-sided",
        )
    )
    p_treatment_normal = float(
        np.sin(np.arcsin(np.sqrt(p_control)) + h_mde / 2) ** 2
    )
    return {
        "alpha": float(alpha),
        "target_power": float(target_power),
        "p_control": float(p_control),
        "n_treatment": int(n_treatment),
        "n_control": int(n_control),
        "direction": "treatment lower than control (negative difference)",
        "mde_diff": float(root),
        "mde_pp": float(abs(root) * 100),
        "p_treatment_at_mde": float(p_treatment),
        "relative_mde_pct": float(root / p_control * 100),
        "normal_approx_mde_pp": float((p_treatment_normal - p_control) * 100),
        "normal_approx_note": "NormalIndPower on Cohen's h using average arm size; cross-check only",
    }


def required_sample_size(
    p_control: float,
    diff: float,
    n_control_to_treatment_ratio: float,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, Any]:
    """Solve treatment-group n for a given true difference (power_2indep)."""
    def f(n_treatment: float) -> float:
        return float(
            power_proportions_2indep(
                diff,
                p_control,
                n_treatment,
                ratio=n_control_to_treatment_ratio,
                alpha=alpha,
                value=0,
                alternative="two-sided",
                return_results=False,
            )
        ) - target_power

    root = brentq(f, 10.0, 5_000_000.0)
    n_t = math.ceil(root)
    n_c = math.ceil(root * n_control_to_treatment_ratio)
    return {
        "p_control": float(p_control),
        "assumed_diff": float(diff),
        "alpha": float(alpha),
        "target_power": float(target_power),
        "n_treatment": int(n_t),
        "n_control": int(n_c),
        "total": int(n_t + n_c),
        "note": "expected-direction power calculation with the observed control/treatment size ratio; rounded up to whole players",
    }


def build_power_report(
    retention_results: dict[str, Any],
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> dict[str, Any]:
    outcomes: dict[str, Any] = {}
    alpha_bonf = float(retention_results["bonferroni"]["alpha_per_test"])
    for outcome in ("retention_1", "retention_7"):
        res = retention_results["outcomes"][outcome]
        g30 = res["groups"][CONTROL]
        g40 = res["groups"][TREATMENT]
        p_control = float(g30["rate"])
        n_treatment, n_control = int(g40["n"]), int(g30["n"])
        observed_diff = float(g40["rate"] - g30["rate"])
        alphas = {"family_alpha_0_05": float(alpha), "bonferroni_alpha_0_025": alpha_bonf}
        per_alpha: dict[str, Any] = {}
        for label, a in alphas.items():
            mde = minimum_detectable_effect(
                p_control, n_treatment, n_control, alpha=a, target_power=target_power
            )
            mde["achieved_power_at_observed_diff"] = achieved_power(
                p_control, n_treatment, n_control, observed_diff, alpha=a
            )
            per_alpha[label] = mde
        outcomes[outcome] = {
            "p_control": p_control,
            "p_treatment": float(g40["rate"]),
            "observed_diff": observed_diff,
            "observed_diff_pp": observed_diff * 100,
            "n_control": n_control,
            "n_treatment": n_treatment,
            "target_power": float(target_power),
            "by_alpha": per_alpha,
        }
    # Planning examples for the primary 7-day outcome (raw family alpha .05).
    r7 = outcomes["retention_7"]
    ratio = r7["n_control"] / r7["n_treatment"]
    planning = {
        "observed_effect_0_8201pp": required_sample_size(
            r7["p_control"], r7["observed_diff"], ratio, alpha=alpha, target_power=target_power
        ),
        "smaller_effect_0_5pp": required_sample_size(
            r7["p_control"], -0.005, ratio, alpha=alpha, target_power=target_power
        ),
    }
    return {
        "method": "statsmodels.stats.proportion.power_proportions_2indep; two-sided two-proportion z test; actual arm sizes; cross-check NormalIndPower on Cohen's h",
        "alpha_family": float(alpha),
        "bonferroni_alpha_per_test": alpha_bonf,
        "target_power": float(target_power),
        "note": "MDE assumes the observed control rate and actual n; achieved power at the observed diff is a post-hoc design diagnostic, not new evidence",
        "outcomes": outcomes,
        "sample_size_planning_alpha_0_05_power_0_80": planning,
    }


def build_business_report(
    df=None,
    *,
    population: int = 100_000,
    n_boot: int = 10_000,
    seed: int = 42,
    retention_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if df is None:
        df = load_data()
    retention = (
        retention_results
        if retention_results is not None
        else analyze_retention(df, n_boot=n_boot, seed=seed)
    )
    return {
        "meta": {
            "population": int(population),
            "n_players": int(len(df)),
            "effect_direction": "gate_40 minus gate_30",
            "note": "per-population counts are arithmetic extrapolations from randomized-group rates, not forecasts; no revenue/payment data available",
            "alpha_family": 0.05,
            "n_boot": int(n_boot),
            "seed": int(seed),
        },
        "retention_7": translate_retention(retention["outcomes"]["retention_7"], population),
        "retention_1": translate_retention(retention["outcomes"]["retention_1"], population),
        "power_mde": build_power_report(retention),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cookie Cats 阶段 5 业务影响与 MDE")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--population", type=int, default=100_000)
    args = parser.parse_args()
    report = build_business_report(population=args.population)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        out = args.json_out if args.json_out.is_absolute() else ROOT / args.json_out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"\n[saved] {out}", file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
