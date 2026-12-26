"""Rebuild every table and figure from the pinned CSV in one command.

用法（项目根目录）::

    .\\.venv\\Scripts\\python.exe -m src.run_all

输出（相对项目根目录）::

    reports/tables/phase1_data_audit.json
    reports/tables/phase2_descriptive_stats.json
    reports/tables/phase3_retention_tests.json
    reports/tables/phase4_gamerounds_tests.json
    reports/tables/phase5_business_impact.json
    figures/01_group_balance_srm.png
    figures/02_retention_with_ci.png
    figures/03_bootstrap_diff.png
    figures/04_gamerounds_distribution.png

不联网、不改数据；bootstrap 固定 seed=42。Markdown 报告与 notebook 是
这些结果的叙事/复核，不由此脚本改写。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

try:  # python -m src.run_all
    from .business_impact import build_business_report
    from .descriptive_stats import build_descriptive_report
    from .gamerounds_tests import analyze_gamerounds
    from .load_data import ROOT, audit_data, load_data
    from .make_figures import make_all_figures
    from .retention_tests import analyze_retention
except ImportError:  # python src/run_all.py
    from business_impact import build_business_report
    from descriptive_stats import build_descriptive_report
    from gamerounds_tests import analyze_gamerounds
    from load_data import ROOT, audit_data, load_data
    from make_figures import make_all_figures
    from retention_tests import analyze_retention


TABLES_DIR = ROOT / "reports" / "tables"


def _write_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def run_all(seed: int = 42, n_boot: int = 10_000) -> dict[str, Any]:
    started = time.perf_counter()
    df = load_data()  # 校验 SHA-256 + 列名
    outputs: list[Path] = []

    audit = audit_data(df)
    if not audit["all_checks_passed"]:
        raise RuntimeError("数据审计未通过")
    outputs.append(_write_json(TABLES_DIR / "phase1_data_audit.json", audit))

    descriptive = build_descriptive_report(df)
    outputs.append(_write_json(TABLES_DIR / "phase2_descriptive_stats.json", descriptive))

    retention = analyze_retention(df, n_boot=n_boot, seed=seed)
    if not all(v["all_consistency_checks_passed"] for v in retention["outcomes"].values()):
        raise RuntimeError("留存检验一致性检查未通过")
    outputs.append(_write_json(TABLES_DIR / "phase3_retention_tests.json", retention))

    gamerounds = analyze_gamerounds(df, n_boot=n_boot, seed=seed)
    if not gamerounds["all_consistency_checks_passed"]:
        raise RuntimeError("局数分析一致性检查未通过")
    outputs.append(_write_json(TABLES_DIR / "phase4_gamerounds_tests.json", gamerounds))

    business = build_business_report(
        df, n_boot=n_boot, seed=seed, retention_results=retention
    )
    outputs.append(_write_json(TABLES_DIR / "phase5_business_impact.json", business))

    figures = make_all_figures(df, n_boot=n_boot, seed=seed)
    outputs.extend(figures)

    elapsed = time.perf_counter() - started
    for path in outputs:
        print(f"[saved] {path.relative_to(ROOT).as_posix()} ({path.stat().st_size:,} bytes)")
    print(f"Done: {len(outputs)} outputs rebuilt from data/cookie_cats.csv in {elapsed:.1f}s")
    return {
        "outputs": [str(p) for p in outputs],
        "elapsed_seconds": elapsed,
        "seed": seed,
        "n_boot": n_boot,
    }


def main() -> None:
    run_all()


if __name__ == "__main__":
    main()
