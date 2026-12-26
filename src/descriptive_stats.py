"""Stage 2 descriptive statistics for the Cookie Cats A/B analysis.

用法（项目根目录）::

    .\\.venv\\Scripts\\python.exe src\\descriptive_stats.py --json-out reports/tables/phase2_descriptive_stats.json

口径：
- 留存差 = p_gate_40 − p_gate_30（单位 pp；负值表示实验组更低）。
- 单组留存率的 95% CI 用 Wilson score interval（描述用，不是差值 CI）。
- sum_gamerounds 同时报均值、样本标准差（ddof=1）、中位数与四分位数；
  分位数用 pandas 默认 linear 插值。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

try:  # package import
    from .load_data import CONTROL, DATA_PATH, GROUPS, ROOT, TREATMENT, load_data
    from .stats_tests import wilson_interval
except ImportError:  # direct execution
    from load_data import CONTROL, DATA_PATH, GROUPS, ROOT, TREATMENT, load_data
    from stats_tests import wilson_interval


RETENTION_OUTCOMES = ("retention_1", "retention_7")


def retention_summary(df: pd.DataFrame, outcome: str, alpha: float = 0.05) -> dict[str, Any]:
    """Per-group retention rates + Wilson CI, and the descriptive difference."""
    if outcome not in RETENTION_OUTCOMES:
        raise ValueError(f"未知留存指标：{outcome}")
    groups: dict[str, dict[str, Any]] = {}
    for group in GROUPS:
        s = df.loc[df["version"] == group, outcome]
        n = int(s.size)
        successes = int(s.sum())
        rate = successes / n
        ci = wilson_interval(successes, n, alpha=alpha)
        groups[group] = {
            "n": n,
            "successes": successes,
            "failures": n - successes,
            "rate": float(rate),
            "rate_pct": float(rate * 100),
            "wilson_lo": ci["lower"],
            "wilson_hi": ci["upper"],
            "wilson_lo_pct": ci["lower"] * 100,
            "wilson_hi_pct": ci["upper"] * 100,
        }
    p_control = groups[CONTROL]["rate"]
    p_treatment = groups[TREATMENT]["rate"]
    diff = p_treatment - p_control
    return {
        "outcome": outcome,
        "alpha": float(alpha),
        "ci_method": "Wilson score interval per group (descriptive; not a difference CI)",
        "groups": groups,
        "diff_treatment_minus_control": float(diff),
        "diff_pp": float(diff * 100),
        "relative_lift_pct": float(diff / p_control * 100),
    }


def _gamerounds_block(sub: pd.DataFrame) -> dict[str, Any]:
    s = sub["sum_gamerounds"]
    n = int(s.size)
    max_row = sub.loc[s.idxmax()]
    return {
        "n": n,
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)),
        "min": float(s.min()),
        "p25": float(s.quantile(0.25)),
        "median": float(s.median()),
        "p75": float(s.quantile(0.75)),
        "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
        "max": float(s.max()),
        "total_rounds": int(s.sum()),
        "zero_count": int((s == 0).sum()),
        "zero_share_pct": float((s == 0).mean() * 100),
        "over_1000_count": int((s > 1000).sum()),
        "over_1000_share_pct": float((s > 1000).mean() * 100),
        "max_row": {
            "userid": int(max_row["userid"]),
            "version": str(max_row["version"]),
            "sum_gamerounds": int(max_row["sum_gamerounds"]),
            "retention_1": bool(max_row["retention_1"]),
            "retention_7": bool(max_row["retention_7"]),
        },
    }


def gamerounds_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Group + overall summaries of the heavy-tailed count metric."""
    s = df["sum_gamerounds"]
    groups = {
        group: _gamerounds_block(df.loc[df["version"] == group]) for group in GROUPS
    }
    q995 = float(s.quantile(0.995))
    return {
        "groups": groups,
        "overall": _gamerounds_block(df),
        "std_ddof": 1,
        "quantile_method": "linear interpolation (pandas default)",
        "tail": {
            "over_100_count": int((s > 100).sum()),
            "over_100_share_pct": float((s > 100).mean() * 100),
            "at_most_100_count": int((s <= 100).sum()),
            "at_most_100_share_pct": float((s <= 100).mean() * 100),
            "q995": q995,
            "over_q995_count": int((s > q995).sum()),
            "over_q995_share_pct": float((s > q995).mean() * 100),
            "top_0_5pct_nominal_count": float(len(s) * 0.005),
        },
    }


def build_descriptive_report(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "n_players": int(len(df)),
        "retention": {outcome: retention_summary(df, outcome) for outcome in RETENTION_OUTCOMES},
        "gamerounds": gamerounds_summary(df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cookie Cats 阶段 2 描述统计")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    df = load_data()
    report = build_descriptive_report(df)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        out = args.json_out if args.json_out.is_absolute() else ROOT / args.json_out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"\n[saved] {out}", file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
