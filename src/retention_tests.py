"""Stage 3: formal retention tests for the Cookie Cats A/B experiment.

用法（项目根目录）::

    .\\.venv\\Scripts\\python.exe src\\retention_tests.py --json-out reports/tables/phase3_retention_tests.json

符号约定（与阶段 1 预写口径一致）：
- 效果方向：``gate_40 − gate_30``，负值 = 实验组更低；
- ``proportions_ztest([c30, c40], [n30, n40])`` 的 z 方向是
  ``gate_30 − gate_40``（正值 = 对照组更高），所以 z 与效果量符号相反；
- 所有差值 CI 都把实验组作为 group1，方向同为 ``gate_40 − gate_30``。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # package import
    from .load_data import CONTROL, ROOT, TREATMENT, load_data
    from .stats_tests import (
        bonferroni_correction,
        bootstrap_diff_proportions,
        chi2_independence,
        cohens_h,
        difference_ci,
        two_proportion_ztest,
    )
except ImportError:  # direct execution
    from load_data import CONTROL, ROOT, TREATMENT, load_data
    from stats_tests import (
        bonferroni_correction,
        bootstrap_diff_proportions,
        chi2_independence,
        cohens_h,
        difference_ci,
        two_proportion_ztest,
    )


RETENTION_OUTCOMES = ("retention_1", "retention_7")


def analyze_retention(
    df: pd.DataFrame,
    outcomes: tuple[str, ...] = RETENTION_OUTCOMES,
    *,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all pre-specified primary retention analyses and return JSON-ready results."""
    unknown = [o for o in outcomes if o not in RETENTION_OUTCOMES]
    if unknown:
        raise ValueError(f"未知 primary outcome：{unknown}")
    results: dict[str, Any] = {}
    raw_p: dict[str, float] = {}
    for outcome in outcomes:
        s30 = df.loc[df["version"] == CONTROL, outcome]
        s40 = df.loc[df["version"] == TREATMENT, outcome]
        n30, n40 = int(s30.size), int(s40.size)
        c30, c40 = int(s30.sum()), int(s40.sum())
        p30, p40 = c30 / n30, c40 / n40
        diff = p40 - p30

        zres = two_proportion_ztest([c30, c40], [n30, n40])
        # 行：gate_30、gate_40；列：[未留存=False, 留存=True]
        table = [[n30 - c30, c30], [n40 - c40, c40]]
        chi = chi2_independence(table, correction=False)
        wald = difference_ci(c40, n40, c30, n30, method="wald", alpha=alpha)
        newcombe = difference_ci(c40, n40, c30, n30, method="newcomb", alpha=alpha)
        h = cohens_h(p40, p30)
        boot = bootstrap_diff_proportions(
            c40, n40, c30, n30, n_boot=n_boot, seed=seed, alpha=alpha
        )
        consistency = {
            "chi2_equals_z_squared": bool(
                np.isclose(chi["chi2"], zres["z"] ** 2, rtol=1e-10, atol=1e-10)
            ),
            "chi2_p_equals_z_p": bool(
                np.isclose(chi["p_value"], zres["p_value"], rtol=1e-10, atol=1e-10)
            ),
            "wald_and_newcombe_same_direction": bool(
                np.sign(wald["lower"]) == np.sign(newcombe["lower"])
                and np.sign(wald["upper"]) == np.sign(newcombe["upper"])
            ),
            "bootstrap_mean_close_to_point": bool(
                abs(boot["boot_mean"] - diff) < 0.002
            ),
        }
        raw_p[outcome] = zres["p_value"]
        results[outcome] = {
            "outcome": outcome,
            "groups": {
                CONTROL: {"n": n30, "successes": c30, "failures": n30 - c30, "rate": p30, "rate_pct": p30 * 100},
                TREATMENT: {"n": n40, "successes": c40, "failures": n40 - c40, "rate": p40, "rate_pct": p40 * 100},
            },
            "contingency_table": {
                "rows": [CONTROL, TREATMENT],
                "columns": ["not_retained_false", "retained_true"],
                "counts": table,
            },
            "effect": {
                "direction": "gate_40 minus gate_30 (negative = experimental group lower)",
                "diff": float(diff),
                "diff_pp": float(diff * 100),
                "relative_lift": float(diff / p30),
                "relative_lift_pct": float(diff / p30 * 100),
                "cohens_h": h["cohens_h"],
                "cohens_h_abs": h["abs_h"],
                "cohens_h_magnitude": h["magnitude"],
                "ci_wald": wald,
                "ci_newcombe": newcombe,
            },
            "z_test": {
                "statistic": zres["z"],
                "z": zres["z"],
                "p_value": zres["p_value"],
                "alternative": zres["alternative"],
                "direction": "gate_30 minus gate_40 (positive z = control group higher)",
                "z_if_treatment_minus_control": -zres["z"],
                "pooled_rate": zres["pooled_rate"],
                "method": "statsmodels.stats.proportion.proportions_ztest (pooled under H0)",
            },
            "chi_square": chi,
            "bootstrap": boot,
            "consistency_checks": consistency,
            "all_consistency_checks_passed": all(consistency.values()),
        }

    bonf = bonferroni_correction(raw_p, alpha=alpha)
    for outcome in outcomes:
        bt = bonf["tests"][outcome]
        results[outcome]["bonferroni"] = bt
        effect = results[outcome]["effect"]
        results[outcome]["decision"] = {
            "reject_h0_after_bonferroni": bt["reject_h0"],
            "direction": (
                "gate_40 lower" if effect["diff"] < 0 else "gate_40 higher"
            ),
            "significant_at_raw_alpha_0_05": bool(results[outcome]["z_test"]["p_value"] <= alpha),
        }
    return {
        "meta": {
            "n_players": int(len(df)),
            "primary_outcomes": list(outcomes),
            "family_alpha": float(alpha),
            "effect_direction": "gate_40 minus gate_30 (negative = experimental group lower)",
            "multiple_testing": "Bonferroni across the pre-specified two primary retention outcomes",
            "n_boot": int(n_boot),
            "seed": int(seed),
            "hypotheses": {
                "H0": "p_gate_30 = p_gate_40 for each retention outcome",
                "H1": "p_gate_30 != p_gate_40 (two-sided)",
            },
            "sign_convention_note": (
                "proportions_ztest([c30,c40],[n30,n40]) returns positive z when gate_30 is higher; "
                "the effect and all difference CIs use gate_40 - gate_30, so a negative effect corresponds to positive z."
            ),
        },
        "outcomes": results,
        "bonferroni": bonf,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cookie Cats 阶段 3 留存主检验")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    df = load_data()
    report = analyze_retention(df, n_boot=args.n_boot, seed=args.seed)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        out = args.json_out if args.json_out.is_absolute() else ROOT / args.json_out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"\n[saved] {out}", file=__import__("sys").stderr)
    if not all(v["all_consistency_checks_passed"] for v in report["outcomes"].values()):
        raise SystemExit("一致性检查未通过，请检查检验实现")


if __name__ == "__main__":
    main()
