"""Load the Cookie Cats dataset and run a reproducible data audit.

用法（项目根目录）::

    .\\.venv\\Scripts\\python.exe src\\load_data.py
    .\\.venv\\Scripts\\python.exe src\\load_data.py --json-out reports\\tables\\phase1_data_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

try:  # 作为包导入：from src.load_data import ...
    from .stats_tests import srm_chisquare
except ImportError:  # 直接运行：python src/load_data.py
    from stats_tests import srm_chisquare


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "cookie_cats.csv"

EXPECTED_ROWS = 90_189
EXPECTED_COLUMNS = [
    "userid",
    "version",
    "sum_gamerounds",
    "retention_1",
    "retention_7",
]
EXPECTED_SHA256 = "5ab54d761fbddcd50de7b88e4eaf7837cba4569474f50c043a4d17ee342c46bd"
CONTROL = "gate_30"
TREATMENT = "gate_40"
GROUPS = (CONTROL, TREATMENT)


def sha256_file(path: Path = DATA_PATH) -> str:
    """Return the SHA-256 of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(path: Path = DATA_PATH, *, verify_checksum: bool = True) -> pd.DataFrame:
    """Read ``cookie_cats.csv`` and check its pinned identity.

    默认校验字节哈希，保证分析用的是清单指定的那份公开数据。
    数据是固定的公开数据；如果替换了数据文件，请显式传
    ``verify_checksum=False`` 并更新来源说明。
    """
    path = Path(path)
    actual_hash = sha256_file(path)
    if verify_checksum and actual_hash != EXPECTED_SHA256:
        raise ValueError(
            "cookie_cats.csv 的 SHA-256 与固定版本不一致："
            f"actual={actual_hash}, expected={EXPECTED_SHA256}"
        )
    df = pd.read_csv(path)
    if df.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError(f"列名或顺序不符：{df.columns.tolist()}")
    return df


def audit_data(df: pd.DataFrame, *, path: Path = DATA_PATH) -> dict[str, Any]:
    """Audit structure, legality and group sizes/SRM; return JSON-ready dict."""
    n_rows, n_cols = df.shape
    missing = df.isna().sum()
    dtype_by_col = {col: str(dtype) for col, dtype in df.dtypes.items()}
    version_counts = (
        df["version"].value_counts().reindex(list(GROUPS), fill_value=0).astype(int)
    )
    version_set = set(df["version"].dropna().unique().tolist())
    retention_bool = {
        col: bool(pd.api.types.is_bool_dtype(df[col]))
        for col in ("retention_1", "retention_7")
    }
    gamerounds_is_integer = bool(pd.api.types.is_integer_dtype(df["sum_gamerounds"]))
    gamerounds_min = int(df["sum_gamerounds"].min())
    gamerounds_max = int(df["sum_gamerounds"].max())
    gamerounds_nonnegative_integer = bool(
        gamerounds_is_integer and gamerounds_min >= 0
    )
    checks = {
        "shape_is_90189_by_5": (n_rows, n_cols) == (EXPECTED_ROWS, len(EXPECTED_COLUMNS)),
        "columns_exact": df.columns.tolist() == EXPECTED_COLUMNS,
        "no_missing_values": int(missing.sum()) == 0,
        "userid_is_integer": bool(pd.api.types.is_integer_dtype(df["userid"])),
        "userid_unique": bool(df["userid"].is_unique),
        "no_full_row_duplicates": not bool(df.duplicated().any()),
        "version_has_only_gate_30_and_gate_40": version_set == set(GROUPS),
        "retention_1_is_bool": retention_bool["retention_1"],
        "retention_7_is_bool": retention_bool["retention_7"],
        "sum_gamerounds_nonnegative_integer": gamerounds_nonnegative_integer,
    }
    n30, n40 = int(version_counts[CONTROL]), int(version_counts[TREATMENT])
    shares = version_counts / n_rows * 100
    srm = srm_chisquare([n30, n40])
    srm["share_wilson_95ci_by_group"] = {
        CONTROL: srm["share_wilson_95ci"][0],
        TREATMENT: srm["share_wilson_95ci"][1],
    }
    max_row = df.loc[df["sum_gamerounds"].idxmax()]
    return {
        "file": {
            "path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        },
        "shape": {"rows": int(n_rows), "columns": int(n_cols)},
        "columns": df.columns.tolist(),
        "dtypes": dtype_by_col,
        "head": json.loads(df.head().to_json(orient="records")),
        "missing": {col: int(v) for col, v in missing.items()},
        "missing_total": int(missing.sum()),
        "duplicates": {
            "n_userid": int(df["userid"].nunique()),
            "duplicate_userid_rows": int(df["userid"].duplicated().sum()),
            "duplicate_full_rows": int(df.duplicated().sum()),
        },
        "version": {
            "valid_levels": list(GROUPS),
            "observed_levels": sorted(str(v) for v in version_set),
            "counts": {CONTROL: n30, TREATMENT: n40},
            "share_pct": {k: float(v) for k, v in shares.items()},
            "count_gap_gate_40_minus_gate_30": n40 - n30,
            "share_gap_pp": float(shares[TREATMENT] - shares[CONTROL]),
            "each_share_minus_50_pp": {
                CONTROL: float(shares[CONTROL] - 50.0),
                TREATMENT: float(shares[TREATMENT] - 50.0),
            },
        },
        "retention_1": {
            "dtype_is_bool": retention_bool["retention_1"],
            "n_true": int(df["retention_1"].sum()),
            "n_false": int((~df["retention_1"]).sum()),
        },
        "retention_7": {
            "dtype_is_bool": retention_bool["retention_7"],
            "n_true": int(df["retention_7"].sum()),
            "n_false": int((~df["retention_7"]).sum()),
        },
        "sum_gamerounds": {
            "dtype_is_integer": gamerounds_is_integer,
            "min": gamerounds_min,
            "max": gamerounds_max,
            "negative_count": int((df["sum_gamerounds"] < 0).sum()),
            "non_integer_count": int(
                (df["sum_gamerounds"] % 1 != 0).sum()
                if pd.api.types.is_numeric_dtype(df["sum_gamerounds"])
                else n_rows
            ),
            "zero_count": int((df["sum_gamerounds"] == 0).sum()),
            "over_1000_count": int((df["sum_gamerounds"] > 1000).sum()),
            "max_row": {
                "userid": int(max_row["userid"]),
                "version": str(max_row["version"]),
                "sum_gamerounds": int(max_row["sum_gamerounds"]),
            },
        },
        "srm": srm,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
    }


def assert_valid(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if any structural/legality check fails."""
    result = audit_data(df)
    failed = [name for name, ok in result["checks"].items() if not ok]
    if failed:
        raise ValueError("数据校验失败：" + ", ".join(failed))


def main() -> None:
    parser = argparse.ArgumentParser(description="Cookie Cats 数据审计")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="把审计结果另存为 JSON（自动创建父目录）",
    )
    args = parser.parse_args()
    df = load_data()
    audit = audit_data(df)
    text = json.dumps(audit, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        out = args.json_out if args.json_out.is_absolute() else ROOT / args.json_out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8", newline="\n")
        print(f"\n[saved] {out}", file=__import__("sys").stderr)
    if not audit["all_checks_passed"]:
        failed = [k for k, v in audit["checks"].items() if not v]
        raise SystemExit("审计未通过：" + ", ".join(failed))


if __name__ == "__main__":
    main()
