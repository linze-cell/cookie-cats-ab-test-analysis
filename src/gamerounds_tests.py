"""Stage 4: heavy-tailed gamerounds metric, outlier sensitivity and zero-play check.

用法（项目根目录）::

    .\\.venv\\Scripts\\python.exe src\\gamerounds_tests.py --json-out reports/tables/phase4_gamerounds_tests.json

口径：
- ``sum_gamerounds`` 是次要的行为计数指标，不是确认性 primary outcome；所有
  p 值均为次要/探索性报告，不与两个留存 primary outcome 混在同一家族。
- 均值差、（Welch）t 统计量、Mann-Whitney U 与 bootstrap 均取
  x=gate_40、y=gate_30，所以均值差负值 = 实验组均值更低；rank-biserial
  负值 = 实验组倾向更低（U_x/(nx*ny) 为 x 的随机优势概率）。
- 全量数据是主要报告；截尾仅用于敏感性，不能拿截尾后的 p 值当主结论。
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
        bootstrap_two_sample_mean_and_rank,
        cohens_h,
        difference_ci,
        mann_whitney_analysis,
        two_proportion_ztest,
        welch_mean_diff_test,
    )
except ImportError:  # direct execution
    from load_data import CONTROL, ROOT, TREATMENT, load_data
    from stats_tests import (
        bootstrap_two_sample_mean_and_rank,
        cohens_h,
        difference_ci,
        mann_whitney_analysis,
        two_proportion_ztest,
        welch_mean_diff_test,
    )


OVER_1000 = 1000
TOP_FRACTION = 0.005


def _group_summary(values: np.ndarray) -> dict[str, Any]:
    s = np.asarray(values, dtype=float)
    return {
        "n": int(s.size),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)),
        "min": float(s.min()),
        "p25": float(np.quantile(s, 0.25, method="linear")),
        "median": float(np.median(s)),
        "p75": float(np.quantile(s, 0.75, method="linear")),
        "max": float(s.max()),
        "zero_count": int((s == 0).sum()),
        "zero_share_pct": float((s == 0).mean() * 100),
        "over_1000_count": int((s > OVER_1000).sum()),
    }


def _analyze_population(
    gate40: np.ndarray,
    gate30: np.ndarray,
    *,
    full_n40: int,
    full_n30: int,
    role: str,
    n_boot: int,
    seed: int,
    alpha: float,
) -> dict[str, Any]:
    s40 = np.asarray(gate40, dtype=float)
    s30 = np.asarray(gate30, dtype=float)
    mw = mann_whitney_analysis(s40, s30, alternative="two-sided")
    welch = welch_mean_diff_test(s40, s30, alpha=alpha)
    boot = bootstrap_two_sample_mean_and_rank(
        s40, s30, n_boot=n_boot, seed=seed, alpha=alpha
    )
    checks = {
        "U_groups_sum_to_n1n2": bool(
            np.isclose(mw["U_group1"] + mw["U_group2"], mw["n1"] * mw["n2"])
        ),
        "bootstrap_observed_rank_matches_U": bool(
            np.isclose(boot["rank_biserial"]["observed"], mw["rank_biserial"], atol=1e-12)
        ),
        "bootstrap_observed_mean_matches": bool(
            np.isclose(boot["mean_diff"]["observed"], welch["mean_diff"], atol=1e-10)
        ),
    }
    return {
        "role": role,
        "n_gate_30": int(s30.size),
        "n_gate_40": int(s40.size),
        "removed_gate_30": int(full_n30 - s30.size),
        "removed_gate_40": int(full_n40 - s40.size),
        "removed_total": int(full_n30 - s30.size + full_n40 - s40.size),
        "groups": {
            CONTROL: _group_summary(s30),
            TREATMENT: _group_summary(s40),
        },
        "mean_diff_gate_40_minus_gate_30": float(s40.mean() - s30.mean()),
        "median_diff_gate_40_minus_gate_30": float(np.median(s40) - np.median(s30)),
        "mann_whitney": mw,
        "welch_t": welch,
        "bootstrap": boot,
        "consistency_checks": checks,
        "all_consistency_checks_passed": all(checks.values()),
    }


def zero_rounds_analysis(gate30: np.ndarray, gate40: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """Secondary binary check: share of players with zero game rounds."""
    s30 = np.asarray(gate30)
    s40 = np.asarray(gate40)
    n30, n40 = int(s30.size), int(s40.size)
    c30, c40 = int((s30 == 0).sum()), int((s40 == 0).sum())
    p30, p40 = c30 / n30, c40 / n40
    z = two_proportion_ztest([c40, c30], [n40, n30], alternative="two-sided")
    wald = difference_ci(c40, n40, c30, n30, method="wald", alpha=alpha)
    newcombe = difference_ci(c40, n40, c30, n30, method="newcomb", alpha=alpha)
    h = cohens_h(p40, p30)
    return {
        "role": "secondary zero-inflation check; gate_40 as group1 so positive difference/z = more zero-round players in gate_40",
        "direction": "gate_40 minus gate_30",
        "alpha": float(alpha),
        "groups": {
            CONTROL: {"n": n30, "zero_count": c30, "zero_share": p30, "zero_share_pct": p30 * 100},
            TREATMENT: {"n": n40, "zero_count": c40, "zero_share": p40, "zero_share_pct": p40 * 100},
        },
        "diff_zero_share": float(p40 - p30),
        "diff_pp": float((p40 - p30) * 100),
        "relative_lift_pct": float((p40 - p30) / p30 * 100),
        "z_test": z,
        "ci_wald": wald,
        "ci_newcombe": newcombe,
        "cohens_h": h,
    }


def analyze_gamerounds(
    df: pd.DataFrame,
    *,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Full analysis of gamerounds, predefined trims and exploratory subset."""
    g30_all = df.loc[df["version"] == CONTROL, "sum_gamerounds"].to_numpy(dtype=float)
    g40_all = df.loc[df["version"] == TREATMENT, "sum_gamerounds"].to_numpy(dtype=float)
    full_n30, full_n40 = int(g30_all.size), int(g40_all.size)
    all_values = np.concatenate([g30_all, g40_all])

    q995_overall = float(np.quantile(all_values, 1 - TOP_FRACTION, method="linear"))
    q995_gate30 = float(np.quantile(g30_all, 1 - TOP_FRACTION, method="linear"))
    q995_gate40 = float(np.quantile(g40_all, 1 - TOP_FRACTION, method="linear"))

    populations: dict[str, dict[str, Any]] = {}
    specs = [
        (
            "full",
            g40_all,
            g30_all,
            "PRIMARY secondary-metric analysis: all players, two-sided Mann-Whitney U; no exclusions",
        ),
        (
            "excluding_over_1000",
            g40_all[g40_all <= OVER_1000],
            g30_all[g30_all <= OVER_1000],
            "SENSITIVITY: remove players with sum_gamerounds > 1000 in each group",
        ),
        (
            "trimmed_top_0_5pct_overall",
            g40_all[g40_all <= q995_overall],
            g30_all[g30_all <= q995_overall],
            "SENSITIVITY: remove the top 0.5% of the full sample by rounds (global P99.5 cutoff)",
        ),
        (
            "trimmed_top_0_5pct_within_group",
            g40_all[g40_all <= q995_gate40],
            g30_all[g30_all <= q995_gate30],
            "SENSITIVITY (additional): remove the top 0.5% separately inside each group",
        ),
        (
            "exploratory_players_with_gt0_rounds",
            g40_all[g40_all > 0],
            g30_all[g30_all > 0],
            "EXPLORATORY POST HOC ONLY: players who played at least one round; not confirmatory",
        ),
    ]
    for name, g40, g30, role in specs:
        populations[name] = _analyze_population(
            g40,
            g30,
            full_n40=full_n40,
            full_n30=full_n30,
            role=role,
            n_boot=n_boot,
            seed=seed,
            alpha=alpha,
        )
    zero = zero_rounds_analysis(g30_all, g40_all, alpha=alpha)
    return {
        "meta": {
            "metric": "sum_gamerounds",
            "metric_role": "secondary behavioral count metric; not in the confirmatory primary retention family",
            "n_players": int(len(df)),
            "direction": "mean/t tests use gate_40 minus gate_30; Mann-Whitney x=gate_40, y=gate_30, negative rank-biserial = gate_40 tends lower",
            "primary_analysis": "full data, two-sided Mann-Whitney U; all trimming/subset results are sensitivity or exploratory only",
            "alpha": float(alpha),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "std_ddof": 1,
            "quantile_method": "linear (numpy default)",
            "trim_rules": {
                "excluding_over_1000": "remove sum_gamerounds > 1000 (strictly greater) in both groups",
                "q995_overall_threshold": q995_overall,
                "top_0_5pct_overall_rule": "remove observed sum_gamerounds > full-sample 99.5th percentile",
                "q995_gate30_threshold": q995_gate30,
                "q995_gate40_threshold": q995_gate40,
                "top_0_5pct_within_group_rule": "remove each group's observations > that group's own 99.5th percentile",
                "exploratory_active_rule": "sum_gamerounds > 0 (played at least one round); post hoc exploratory only",
            },
            "multiplicity_note": "Gamerounds is secondary/exploratory; p-values are nominal, no confirmatory claim, and borderline trim results must not be cherry-picked.",
        },
        "populations": populations,
        "zero_rounds": zero,
        "all_consistency_checks_passed": all(
            block["all_consistency_checks_passed"] for block in populations.values()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cookie Cats 阶段 4 局数指标与异常值敏感性")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    df = load_data()
    report = analyze_gamerounds(df, n_boot=args.n_boot, seed=args.seed)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        out = args.json_out if args.json_out.is_absolute() else ROOT / args.json_out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"\n[saved] {out}", file=__import__("sys").stderr)
    if not report["all_consistency_checks_passed"]:
        raise SystemExit("一致性检查未通过，请检查实现")


if __name__ == "__main__":
    main()
