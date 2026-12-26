"""Reusable statistical tests for the Cookie Cats A/B analysis.

本模块只放与业务结论直接相关的检验函数；每个函数都返回可序列化的
字典，便于脚本、notebook 和报告共用同一套结果。
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import chisquare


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
