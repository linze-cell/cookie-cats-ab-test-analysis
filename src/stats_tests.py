"""Reusable statistical tests for the Cookie Cats A/B analysis.

本模块只放与业务结论直接相关的检验函数；每个函数都返回可序列化的
字典，便于脚本、notebook 和报告共用同一套结果。
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import chisquare
from statsmodels.stats.proportion import proportion_confint


def srm_chisquare(
    observed: Sequence[int],
    expected_ratio: Sequence[float] = (0.5, 0.5),
) -> dict[str, Any]:
    """Sample Ratio Mismatch: chi-square goodness-of-fit test.

    原假设：各分组真实分配比例等于设计比例 ``expected_ratio``。
    仅检验分组人数，不检验组间结果指标。
    """
    obs = np.asarray(observed, dtype=float)
    ratio = np.asarray(expected_ratio, dtype=float)
    if obs.ndim != 1 or obs.size < 2:
        raise ValueError("observed 必须是一维、至少两个分组")
    if ratio.shape != obs.shape:
        raise ValueError("expected_ratio 必须与 observed 等长")
    if np.any(obs < 0) or np.any(ratio < 0) or ratio.sum() <= 0:
        raise ValueError("观测人数与期望比例必须非负，且比例和为正")
    n = int(obs.sum())
    expected = ratio / ratio.sum() * n
    result = chisquare(f_obs=obs, f_exp=expected)
    return {
        "test": "chi-square goodness-of-fit (SRM)",
        "chi2": float(result.statistic),
        "dof": int(obs.size - 1),
        "p_value": float(result.pvalue),
        "n": n,
        "observed": [int(x) for x in obs],
        "expected": [float(x) for x in expected],
        "observed_share_pct": [float(x) for x in obs / n * 100],
        "expected_share_pct": [float(x) for x in ratio / ratio.sum() * 100],
    }


def wilson_interval(successes: int, n: int, alpha: float = 0.05) -> dict[str, Any]:
    """Wilson score interval for one binomial proportion.

    用于阶段 2 的分组留存率误差棒（描述性单组区间）。它的覆盖率在大样本/
    小样本下都比 Wald 区间稳；它不是两组差值的置信区间。
    """
    if n <= 0 or not (0 <= successes <= n):
        raise ValueError("要求 n > 0 且 0 <= successes <= n")
    if not (0 < alpha < 1):
        raise ValueError("alpha 必须在 (0, 1) 内")
    lo, hi = proportion_confint(successes, n, alpha=alpha, method="wilson")
    return {
        "method": "wilson",
        "alpha": float(alpha),
        "successes": int(successes),
        "n": int(n),
        "rate": float(successes / n),
        "lower": float(lo),
        "upper": float(hi),
    }
