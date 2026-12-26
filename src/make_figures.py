"""Generate publication-ready figures for the Cookie Cats A/B analysis.

用法（项目根目录）::

    .\\.venv\\Scripts\\python.exe src\\make_figures.py

阶段 2：图 1（分组均衡/SRM）、图 2（留存率 + Wilson 95% CI）、
图 4（局数分布：截断直方图 + symlog 箱线图）。
阶段 3 会追加图 3（bootstrap 差值分布）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv" / "mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullLocator

try:  # package import
    from .descriptive_stats import retention_summary
    from .load_data import CONTROL, GROUPS, TREATMENT, load_data
    from .stats_tests import bootstrap_diff_proportions, srm_chisquare
except ImportError:  # direct execution
    from descriptive_stats import retention_summary
    from load_data import CONTROL, GROUPS, TREATMENT, load_data
    from stats_tests import bootstrap_diff_proportions, srm_chisquare


FIGURES_DIR = ROOT / "figures"

COLORS = {CONTROL: "#4C78A8", TREATMENT: "#F58518"}
SHORT_LABEL = {CONTROL: "gate_30（对照）", TREATMENT: "gate_40（实验）"}
FULL_LABEL = {CONTROL: "gate_30\n对照｜首门 Lv30", TREATMENT: "gate_40\n实验｜首门 Lv40"}

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.edgecolor": "#444444",
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 180,
}


def _save(fig: plt.Figure, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_group_balance_srm(df, out_path: Path | None = None) -> Path:
    """Figure 1: observed group sizes against the 50/50 expected count."""
    out_path = Path(out_path) if out_path is not None else FIGURES_DIR / "01_group_balance_srm.png"
    counts = df["version"].value_counts().reindex(list(GROUPS)).astype(int)
    shares = counts / counts.sum() * 100
    srm = srm_chisquare(counts.tolist())
    expected = srm["expected"][0]
    x = np.arange(len(GROUPS))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(8.8, 5.9))
        bars = ax.bar(
            x,
            counts.values,
            width=0.56,
            color=[COLORS[g] for g in GROUPS],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.axhline(
            expected,
            color="#2F2F2F",
            linestyle=(0, (5, 4)),
            linewidth=1.6,
            zorder=5,
            label=f"50/50 设计的期望人数：{expected:,.1f} 人",
        )
        ax.set_xticks(x, [FULL_LABEL[g] for g in GROUPS])
        ax.set_ylabel("玩家数（人）")
        # 留出足够头部空间，避免 SRM 说明框和柱顶人数标注互相遮挡。
        ax.set_ylim(0, float(counts.max()) * 1.68)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.75, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.bar_label(
            bars,
            labels=[f"{int(n):,} 人\n{share:.2f}%" for n, share in zip(counts, shares)],
            padding=8,
            fontsize=11,
            linespacing=1.45,
            color="#1F1F1F",
        )
        ax.text(
            0.018,
            0.975,
            "SRM 卡方拟合优度\n"
            f"χ²({srm['dof']}) = {srm['chi2']:.2f}，p = {srm['p_value']:.4g}\n"
            "H0：真实分配比例 50/50",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.2,
            linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFF3E0", edgecolor="#D9A55B"),
            zorder=7,
        )
        ax.legend(loc="upper right", frameon=False, fontsize=9.5, handlelength=2.8)
        ax.set_title("图 1｜分组人数与 50/50 期望：轻微 SRM（p < 0.05）", pad=16)
        fig.text(
            0.5,
            0.012,
            "观测差 789 人；两组占比差 0.8748pp（各相对 50% 偏离 0.4374pp）。未删人、未重新分组。",
            ha="center",
            fontsize=9.3,
            color="#444444",
        )
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        return _save(fig, out_path)


def plot_retention_with_ci(
    retention_summaries: dict[str, dict[str, Any]], out_path: Path | None = None
) -> Path:
    """Figure 2: per-group retention with Wilson 95% CI error bars."""
    out_path = Path(out_path) if out_path is not None else FIGURES_DIR / "02_retention_with_ci.png"
    display = {"retention_1": "1 日留存 · retention_1", "retention_7": "7 日留存 · retention_7"}
    x = np.arange(2)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.9), sharey=True)
        for ax, outcome in zip(axes, ("retention_1", "retention_7")):
            summary = retention_summaries[outcome]
            g = summary["groups"]
            rates = np.array([g[k]["rate_pct"] for k in GROUPS], dtype=float)
            lows = np.array([g[k]["wilson_lo_pct"] for k in GROUPS], dtype=float)
            highs = np.array([g[k]["wilson_hi_pct"] for k in GROUPS], dtype=float)
            errors = np.vstack([rates - lows, highs - rates])
            ax.bar(
                x,
                rates,
                width=0.56,
                color=[COLORS[k] for k in GROUPS],
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
            ax.errorbar(
                x,
                rates,
                yerr=errors,
                fmt="none",
                ecolor="#1F1F1F",
                elinewidth=1.7,
                capsize=7,
                capthick=1.8,
                zorder=6,
            )
            for i, k in enumerate(GROUPS):
                ax.text(
                    i,
                    highs[i] + 0.9,
                    f"{rates[i]:.2f}%\n[{lows[i]:.2f}, {highs[i]:.2f}]",
                    ha="center",
                    va="bottom",
                    fontsize=10.2,
                    linespacing=1.35,
                    color="#1F1F1F",
                )
            ax.set_xticks(x, [SHORT_LABEL[k] for k in GROUPS])
            ax.set_ylim(0, 56)
            ax.set_yticks([0, 10, 20, 30, 40, 50])
            ax.set_yticklabels([f"{t}%" for t in [0, 10, 20, 30, 40, 50]])
            ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.75, zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(display[outcome], fontsize=13.5, pad=10)
            ax.set_xlabel(
                f"描述性差值（实验 − 对照）= {summary['diff_pp']:+.2f}pp",
                fontsize=10.8,
                labelpad=8,
            )
        axes[0].set_ylabel("留存率（%）")
        handles = [Patch(facecolor=COLORS[k], label=SHORT_LABEL[k]) for k in GROUPS]
        fig.suptitle("图 2｜两组留存率与 Wilson 95% CI（误差棒）", fontsize=15.5, fontweight="bold", y=0.985)
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.943),
            ncol=2,
            frameon=False,
            fontsize=10.3,
        )
        fig.text(
            0.5,
            0.015,
            "误差棒：各组单比例 Wilson 95% CI（描述用），不是两组差值的 CI；显著性检验与差值 CI 见阶段 3。",
            ha="center",
            fontsize=9.3,
            color="#444444",
        )
        fig.tight_layout(rect=(0, 0.06, 1, 0.885))
        return _save(fig, out_path)


def plot_gamerounds_distribution(df, out_path: Path | None = None) -> Path:
    """Figure 4: truncated histogram + per-group symlog boxplots with outliers."""
    out_path = (
        Path(out_path) if out_path is not None else FIGURES_DIR / "04_gamerounds_distribution.png"
    )
    s_all = df["sum_gamerounds"]
    cutoff = 100
    shown = s_all[s_all <= cutoff]
    shown_n = int(shown.size)
    over_n = int((s_all > cutoff).sum())
    shown_pct = shown_n / len(s_all) * 100
    over_pct = over_n / len(s_all) * 100
    median = float(s_all.median())
    mean = float(s_all.mean())
    max_row = df.loc[s_all.idxmax()]
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(12.2, 9.4))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.46)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])

        # (A) Histogram of the typical range, one bin per game round.
        bins = np.arange(0, cutoff + 2, 1)
        ax1.hist(
            shown,
            bins=bins,
            color=COLORS[CONTROL],
            edgecolor="white",
            linewidth=0.35,
            alpha=0.95,
            zorder=3,
        )
        ax1.axvline(median, color="#1F1F1F", linestyle="--", linewidth=1.5, zorder=5, label="中位数")
        ax1.axvline(mean, color="#C44E52", linestyle=":", linewidth=1.9, zorder=5, label="均值")
        ax1.set_xlim(0, 102)
        ax1.set_ylim(0, float(np.max(np.unique(shown, return_counts=True)[1])) * 1.20)
        ax1.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax1.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.7, zorder=0)
        ax1.set_axisbelow(True)
        ax1.spines[["top", "right"]].set_visible(False)
        ax1.set_title("(A) 全量局数直方图：坐标截断到 0–100 局", loc="left", pad=12)
        ax1.set_xlabel("sum_gamerounds（安装后前 14 天游戏局数）")
        ax1.set_ylabel("玩家数（人）")
        ax1.text(
            0.985,
            0.965,
            f"图示范围：0–100 局，{shown_n:,} 人（{shown_pct:.2f}%）\n"
            f"未显示：>100 局，{over_n:,} 人（{over_pct:.2f}%）\n"
            f"全量最大值：{int(max_row['sum_gamerounds']):,} 局"
            f"（{max_row['version']}，userid={int(max_row['userid'])}）",
            transform=ax1.transAxes,
            ha="right",
            va="top",
            fontsize=9.8,
            linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.42", facecolor="#FFF3E0", edgecolor="#D9A55B"),
            zorder=8,
        )
        ax1.legend(
            handles=[
                Line2D([0], [0], color="#1F1F1F", linestyle="--", lw=1.5, label=f"中位数 = {median:.0f} 局"),
                Line2D([0], [0], color="#C44E52", linestyle=":", lw=1.9, label=f"均值 = {mean:.2f} 局（全量）"),
            ],
            loc="upper right",
            bbox_to_anchor=(1.0, 0.66),
            frameon=False,
            fontsize=9.8,
        )

        # (B) Boxplots by group on a symlog scale (keeps zeros and the tail visible).
        data = [
            df.loc[df["version"] == group, "sum_gamerounds"].to_numpy() for group in GROUPS
        ]
        positions = [1, 2]
        bp = ax2.boxplot(
            data,
            positions=positions,
            widths=0.36,
            patch_artist=True,
            showfliers=True,
            whis=1.5,
            boxprops=dict(edgecolor="#333333", linewidth=1.25),
            medianprops=dict(color="#111111", linewidth=1.8),
            whiskerprops=dict(color="#555555", linewidth=1.25),
            capprops=dict(color="#555555", linewidth=1.25),
            flierprops=dict(
                marker="o",
                markersize=2.6,
                markerfacecolor="#7F868F",
                markeredgecolor="none",
                alpha=0.68,
            ),
            zorder=2,
        )
        for patch, group in zip(bp["boxes"], GROUPS):
            patch.set_facecolor(COLORS[group])
            patch.set_alpha(0.68)
        ax2.set_yscale("symlog", linthresh=10, linscale=0.9, base=10)
        ticks = [0, 10, 100, 1000, 10000, 50000]
        ax2.set_yticks(ticks)
        ax2.set_yticklabels([f"{t:,}" for t in ticks])
        ax2.yaxis.set_minor_locator(NullLocator())
        ax2.set_ylim(-1, 250000)
        ax2.set_xlim(0.5, 2.5)
        ax2.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.7, zorder=0)
        ax2.set_axisbelow(True)
        ax2.spines[["top", "right"]].set_visible(False)
        rng = np.random.default_rng(42)
        for pos, group, values in zip(positions, GROUPS, data):
            tail = values[values > 1000]
            jitter = rng.uniform(-0.095, 0.095, size=tail.size)
            ax2.scatter(
                pos + jitter,
                tail,
                s=18,
                facecolor="#C62828",
                edgecolor="white",
                linewidth=0.35,
                alpha=0.85,
                zorder=6,
            )
        ax2.set_xticks(
            positions,
            [
                f"{group}\n中位数 {float(np.median(values)):.0f} 局 · n={len(values):,}"
                for group, values in zip(GROUPS, data)
            ],
            fontsize=10.5,
        )
        ax2.set_ylabel("sum_gamerounds（局）")
        ax2.set_title(
            "(B) 分组箱线图（symlog 纵轴）：灰点 = 箱线图离群点，红点 = >1000 局",
            loc="left",
            pad=12,
        )
        ax2.text(
            0.985,
            0.96,
            f">1000 局（红点）：gate_30 = {int((data[0] > 1000).sum()):,} 人，"
            f"gate_40 = {int((data[1] > 1000).sum()):,} 人\n"
            f"最大值：gate_30 = {int(data[0].max()):,} 局，gate_40 = {int(data[1].max()):,} 局",
            transform=ax2.transAxes,
            ha="right",
            va="top",
            fontsize=9.8,
            linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.42", facecolor="#FFF3E0", edgecolor="#D9A55B"),
            zorder=9,
        )
        fig.suptitle(
            "图 4｜sum_gamerounds 重尾分布：均值被极值拉高，中位数更稳健",
            fontsize=15.5,
            fontweight="bold",
            y=0.985,
        )
        fig.text(
            0.5,
            0.012,
            f"全量 n={len(s_all):,}；P25={s_all.quantile(.25):.0f}、中位数={median:.0f}、P75={s_all.quantile(.75):.0f}、"
            f"均值={mean:.2f}、标准差={s_all.std(ddof=1):.2f}、最大值={s_all.max():,.0f}。"
            "箱体 = Q1–Q3，中线 = 中位数，须 = 1.5×IQR 内最远观测；symlog 使箱体与尾部同时可见。",
            ha="center",
            fontsize=9.2,
            color="#444444",
        )
        fig.subplots_adjust(left=0.085, right=0.975, top=0.9, bottom=0.085)
        return _save(fig, out_path)


def plot_bootstrap_diff(
    df,
    out_path: Path | None = None,
    *,
    n_boot: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Path:
    """Figure 3: bootstrap distributions of the retention-rate differences (pp)."""
    out_path = Path(out_path) if out_path is not None else FIGURES_DIR / "03_bootstrap_diff.png"
    display = {"retention_1": "1 日留存 · retention_1", "retention_7": "7 日留存 · retention_7"}
    colors = {"retention_1": "#4C78A8", "retention_7": "#7A5195"}
    panels: dict[str, dict[str, Any]] = {}
    for outcome in ("retention_1", "retention_7"):
        s30 = df.loc[df["version"] == CONTROL, outcome]
        s40 = df.loc[df["version"] == TREATMENT, outcome]
        panels[outcome] = bootstrap_diff_proportions(
            int(s40.sum()),
            int(s40.size),
            int(s30.sum()),
            int(s30.size),
            n_boot=n_boot,
            seed=seed,
            alpha=alpha,
            return_draws=True,
        )
    bins_pp = np.arange(-2.05, 0.81, 0.05)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.0), sharex=True)
        for ax, outcome in zip(axes, ("retention_1", "retention_7")):
            b = panels[outcome]
            draws_pp = np.asarray(b["draws"]) * 100
            lo_pp, hi_pp = b["ci_low_pp"], b["ci_high_pp"]
            obs_pp = b["diff_pp"]
            ax.axvspan(lo_pp, hi_pp, color=colors[outcome], alpha=0.13, linewidth=0, zorder=1)
            counts, _, _ = ax.hist(
                draws_pp,
                bins=bins_pp,
                color=colors[outcome],
                edgecolor="white",
                linewidth=0.35,
                alpha=0.9,
                zorder=3,
            )
            ax.set_ylim(0, float(counts.max()) * 1.62)
            ax.axvline(0, color="#1F1F1F", linestyle="--", linewidth=1.6, zorder=5)
            ax.axvline(
                lo_pp,
                color="#3B3B3B",
                linestyle=":",
                linewidth=1.6,
                zorder=6,
            )
            ax.axvline(
                hi_pp,
                color="#3B3B3B",
                linestyle=":",
                linewidth=1.6,
                zorder=6,
            )
            ax.axvline(obs_pp, color="#C0392B", linestyle="-", linewidth=2.0, zorder=7)
            ax.set_title(display[outcome], fontsize=13.5, pad=10)
            ax.set_xlabel("留存率差（pp，gate_40 − gate_30）", fontsize=11, labelpad=8)
            ax.set_xlim(-2.05, 0.8)
            ax.set_xticks([-2, -1.5, -1, -0.5, 0, 0.5])
            ax.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.75, zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="y", labelsize=10)
            crosses = bool(lo_pp < 0 < hi_pp)
            feasibility = "CI 跨 0" if crosses else "CI 不含 0"
            ax.text(
                0.022,
                0.972,
                f"95% 百分位 CI：[{lo_pp:.3f}, {hi_pp:+.3f}] pp\n"
                f"{feasibility} · bootstrap 均值 {b['boot_mean_pp']:.3f} pp\n"
                f"P(diff > 0) = {b['prob_diff_gt_zero'] * 100:.2f}%",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9.8,
                linespacing=1.5,
                bbox=dict(boxstyle="round,pad=0.42", facecolor="#FFF8EC", edgecolor="#D9A55B"),
                zorder=10,
            )
        axes[0].set_ylabel("bootstrap 重采样次数")
        axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        handles = [
            Patch(facecolor=colors["retention_1"], edgecolor="none", label=f"1 日 bootstrap 分布（{n_boot:,} 次）"),
            Patch(facecolor=colors["retention_7"], edgecolor="none", label=f"7 日 bootstrap 分布（{n_boot:,} 次）"),
            Patch(facecolor="#C7D6E4", alpha=0.8, edgecolor="none", label="95% 百分位 CI 区间"),
            Line2D([0], [0], color="#C0392B", lw=2.0, label="观测差值（点估计）"),
            Line2D([0], [0], color="#3B3B3B", linestyle=":", lw=1.6, label="CI 的 2.5% / 97.5% 分位点"),
            Line2D([0], [0], color="#1F1F1F", linestyle="--", lw=1.6, label="0 = 无差异"),
        ]
        fig.suptitle(
            f"图 3｜{n_boot:,} 次 bootstrap：留存率差（gate_40 − gate_30）的抽样分布",
            fontsize=15.2,
            fontweight="bold",
            y=0.985,
        )
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.945),
            ncol=3,
            frameon=False,
            fontsize=9.3,
            columnspacing=1.4,
            handlelength=1.9,
        )
        fig.text(
            0.5,
            0.015,
            "每组按原样本量有放回重采样；对 0/1 数据，成功数 ~ Binomial(n, p_hat) 与逐条重采样同分布。"
            "固定种子 42，百分位法取 2.5%/97.5%；bootstrap 用于 CI 交叉验证，双侧 p 值来自解析 z 检验。",
            ha="center",
            fontsize=9.0,
            color="#444444",
        )
        fig.tight_layout(rect=(0, 0.065, 1, 0.865))
        return _save(fig, out_path)


def make_phase2_figures(df=None, output_dir: Path | None = None) -> list[Path]:
    if df is None:
        df = load_data()
    out_dir = Path(output_dir) if output_dir is not None else FIGURES_DIR
    summaries = {outcome: retention_summary(df, outcome) for outcome in ("retention_1", "retention_7")}
    return [
        plot_group_balance_srm(df, out_dir / "01_group_balance_srm.png"),
        plot_retention_with_ci(summaries, out_dir / "02_retention_with_ci.png"),
        plot_gamerounds_distribution(df, out_dir / "04_gamerounds_distribution.png"),
    ]


def make_bootstrap_figure(
    df=None, output_dir: Path | None = None, *, n_boot: int = 10_000, seed: int = 42
) -> Path:
    if df is None:
        df = load_data()
    out_dir = Path(output_dir) if output_dir is not None else FIGURES_DIR
    return plot_bootstrap_diff(
        df, out_dir / "03_bootstrap_diff.png", n_boot=n_boot, seed=seed
    )


def make_all_figures(
    df=None, output_dir: Path | None = None, *, n_boot: int = 10_000, seed: int = 42
) -> list[Path]:
    if df is None:
        df = load_data()
    paths = make_phase2_figures(df, output_dir)
    paths.append(make_bootstrap_figure(df, output_dir, n_boot=n_boot, seed=seed))
    return paths


def main() -> None:
    paths = make_all_figures()
    for p in paths:
        print(f"[saved] {p} ({Path(p).stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
