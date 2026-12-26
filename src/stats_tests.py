"""Reusable statistical tests for the Cookie Cats A/B analysis.

本模块只放与业务结论直接相关的检验函数；每个函数都返回可序列化的
字典，便于脚本、notebook 和报告共用同一套结果。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import chi2_contingency, chisquare
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
    proportions_ztest,
)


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


def two_proportion_ztest(
    count: Sequence[int],
    nobs: Sequence[int],
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Two-proportion pooled z-test via statsmodels ``proportions_ztest``.

    ``count = [x1, x2]``、``nobs = [n1, n2]``。z 的方向是 group1 − group2：
    正值表示 group1 的率更高。双比例 z 检验在 H0（两组率相等）下用合并
    比例估计标准误；双侧检验的 p 值与 2×2 Pearson 卡方（无连续性校正）
    应一致，且 z² 应等于卡方统计量。
    """
    counts = np.asarray(count, dtype=float)
    ns = np.asarray(nobs, dtype=float)
    if counts.shape != (2,) or ns.shape != (2,):
        raise ValueError("count 与 nobs 必须各含两个分组的观测")
    if np.any(ns <= 0) or np.any(counts < 0) or np.any(counts > ns):
        raise ValueError("要求 nobs > 0 且 0 <= count <= nobs")
    result = proportions_ztest(counts, ns, alternative=alternative)
    return {
        "test": "two-proportion pooled z-test",
        "z": float(result[0]),
        "p_value": float(result[1]),
        "alternative": alternative,
        "count": [int(x) for x in counts],
        "nobs": [int(x) for x in ns],
        "rates": [float(x) for x in counts / ns],
        "pooled_rate": float(counts.sum() / ns.sum()),
        "direction": "group1 minus group2; positive z means group1 has the higher rate",
    }


def chi2_independence(table: Sequence[Sequence[float]], correction: bool = False) -> dict[str, Any]:
    """Pearson chi-square test of independence for a contingency table.

    默认 ``correction=False``（不做 Yates 连续性校正），用于与双比例 z 检验
    交叉验证。2×2 时 Cramér's V = sqrt(chi2 / n)。
    """
    arr = np.asarray(table, dtype=float)
    if arr.ndim != 2 or min(arr.shape) < 2 or np.any(arr < 0) or arr.sum() <= 0:
        raise ValueError("table 应为非负二维列联表，且行、列数至少为 2")
    if np.any(arr.sum(axis=0) == 0) or np.any(arr.sum(axis=1) == 0):
        raise ValueError("table 的行和、列和必须为正")
    result = chi2_contingency(arr, correction=correction)
    n = float(arr.sum())
    min_dim = min(arr.shape) - 1
    return {
        "test": "Pearson chi-square test of independence",
        "chi2": float(result.statistic),
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "dof": int(result.dof),
        "n": int(n),
        # scipy 1.18 renamed the field to expected_freq; older versions used expected.
        "expected": np.asarray(
            result.expected_freq if hasattr(result, "expected_freq") else result.expected,
            dtype=float,
        ).tolist(),
        "correction": bool(correction),
        "cramers_v": float(np.sqrt(result.statistic / (n * min_dim))),
    }


def difference_ci(
    successes1: int,
    n1: int,
    successes2: int,
    n2: int,
    method: str = "wald",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """CI for the risk difference ``p1 - p2`` (statsmodels 2-indep proportions).

    方向是 group1 − group2。若要「实验 − 对照」，把实验组作为 group1。
    ``method='wald'`` 为未合并方差的 Wald 区间；``'newcomb'`` 为
    Newcombe-Wilson 混合得分区间，可用于稳健性对照。
    """
    if n1 <= 0 or n2 <= 0 or not (0 <= successes1 <= n1) or not (0 <= successes2 <= n2):
        raise ValueError("要求 n > 0 且 0 <= successes <= n")
    if not (0 < alpha < 1):
        raise ValueError("alpha 必须在 (0, 1) 内")
    lo, hi = confint_proportions_2indep(
        successes1, n1, successes2, n2, method=method, compare="diff", alpha=alpha
    )
    p1 = successes1 / n1
    p2 = successes2 / n2
    diff = p1 - p2
    return {
        "method": method,
        "alpha": float(alpha),
        "confidence_level": float(1 - alpha),
        "direction": "p1 minus p2",
        "successes1": int(successes1),
        "n1": int(n1),
        "successes2": int(successes2),
        "n2": int(n2),
        "p1": float(p1),
        "p2": float(p2),
        "diff": float(diff),
        "diff_pp": float(diff * 100),
        "lower": float(lo),
        "upper": float(hi),
        "lower_pp": float(lo * 100),
        "upper_pp": float(hi * 100),
    }


def cohens_h(p1: float, p2: float) -> dict[str, Any]:
    """Cohen's h for two proportions: h = 2(arcsin√p1 − arcsin√p2)."""
    if not (0 <= p1 <= 1) or not (0 <= p2 <= 1):
        raise ValueError("p1、p2 必须在 [0, 1] 内")
    h = 2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))
    abs_h = abs(float(h))
    if abs_h < 0.2:
        magnitude = "negligible"
    elif abs_h < 0.5:
        magnitude = "small"
    elif abs_h < 0.8:
        magnitude = "medium"
    else:
        magnitude = "large"
    return {
        "cohens_h": float(h),
        "abs_h": abs_h,
        "magnitude": magnitude,
        "direction": "p1 minus p2",
        "benchmark": "Cohen's conventional thresholds: |h| < 0.2 negligible, < 0.5 small, < 0.8 medium, else large",
    }


def bootstrap_diff_proportions(
    successes1: int,
    n1: int,
    successes2: int,
    n2: int,
    *,
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
    return_draws: bool = False,
) -> dict[str, Any]:
    """Percentile bootstrap for a difference of two independent proportions.

    在两组的观测率 ``p_hat = successes / n`` 下，每次有放回重采样 n 个
    0/1 观测的成功次数等价于 ``Binomial(n, p_hat)``。因此这里直接抽
    ``Binomial(n_i, p_hat_i) / n_i`` 再相减：分布与逐条 case resampling
    相同，但快得多。方向是 group1 − group2。

    固定种子可复现；bootstrap 分布只用于 CI 交叉验证，不取代解析 p 值。
    返回的 ``prob_diff_*`` 是重采样分布的比例，不是双侧 p 值。
    """
    if n_boot <= 0 or not isinstance(n_boot, (int, np.integer)):
        raise ValueError("n_boot 必须是正整数")
    if n1 <= 0 or n2 <= 0 or not (0 <= successes1 <= n1) or not (0 <= successes2 <= n2):
        raise ValueError("要求 n > 0 且 0 <= successes <= n")
    if not (0 < alpha < 1):
        raise ValueError("alpha 必须在 (0, 1) 内")
    p1 = successes1 / n1
    p2 = successes2 / n2
    point = p1 - p2
    rng = np.random.default_rng(seed)
    boot1 = rng.binomial(n1, p1, size=n_boot) / n1
    boot2 = rng.binomial(n2, p2, size=n_boot) / n2
    draws = boot1 - boot2
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    result: dict[str, Any] = {
        "method": "stratified binomial bootstrap; equivalent to within-group case resampling for binary data",
        "direction": "group1 minus group2",
        "successes1": int(successes1),
        "n1": int(n1),
        "successes2": int(successes2),
        "n2": int(n2),
        "p1": float(p1),
        "p2": float(p2),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
        "percentile_method": "linear",
        "percentiles": [float(100 * alpha / 2), float(100 * (1 - alpha / 2))],
        "diff": float(point),
        "diff_pp": float(point * 100),
        "boot_mean": float(draws.mean()),
        "boot_mean_pp": float(draws.mean() * 100),
        "bias": float(draws.mean() - point),
        "bias_pp": float((draws.mean() - point) * 100),
        "boot_se": float(draws.std(ddof=1)),
        "boot_se_pp": float(draws.std(ddof=1) * 100),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci_low_pp": float(lo * 100),
        "ci_high_pp": float(hi * 100),
        "prob_diff_gt_zero": float((draws > 0).mean()),
        "prob_diff_ge_zero": float((draws >= 0).mean()),
        "prob_diff_eq_zero": float((draws == 0).mean()),
        "prob_diff_le_zero": float((draws <= 0).mean()),
        "prob_diff_lt_zero": float((draws < 0).mean()),
    }
    if return_draws:
        result["draws"] = draws
    return result


def bonferroni_correction(
    p_values: Mapping[str, float], alpha: float = 0.05
) -> dict[str, Any]:
    """Bonferroni adjustment for a pre-specified family of p-values.

    返回每个检验的未校正 p、Bonferroni 校正 p（min(1, m*p)）、校正后的
    显著性阈值 alpha/m 与是否拒绝 H0。两个 primary outcomes 时 m=2、
    alpha/m=0.025。
    """
    if not p_values:
        raise ValueError("p_values 不能为空")
    if not (0 < alpha < 1):
        raise ValueError("alpha 必须在 (0, 1) 内")
    m = len(p_values)
    alpha_per_test = alpha / m
    tests: dict[str, dict[str, Any]] = {}
    for name, p in p_values.items():
        pf = float(p)
        if not (0 <= pf <= 1):
            raise ValueError(f"p 值必须在 [0, 1] 内：{name}={pf}")
        adjusted = min(1.0, pf * m)
        tests[name] = {
            "p_raw": pf,
            "p_bonferroni": float(adjusted),
            "reject_h0": bool(adjusted <= alpha),
            "reject_h0_at_alpha_per_test": bool(pf <= alpha_per_test),
        }
    return {
        "method": "Bonferroni",
        "m": m,
        "alpha_family": float(alpha),
        "alpha_per_test": float(alpha_per_test),
        "tests": tests,
        "any_reject": any(t["reject_h0"] for t in tests.values()),
    }
