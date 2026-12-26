# 数据说明

## 来源

- **主数据**：[`cookie_cats.csv`](cookie_cats.csv)，下载自参考仓库
  [ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats](https://github.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats)，
  固定 commit [`ad75e91cd0d5a6e6ca2197e4d8f2ed65a2994e54`](https://github.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats/tree/ad75e91cd0d5a6e6ca2197e4d8f2ed65a2994e54)。
  本仓库实际下载地址（raw）：
  `https://raw.githubusercontent.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats/ad75e91cd0d5a6e6ca2197e4d8f2ed65a2994e54/cookie_cats.csv`
- **同源公开数据集**：[Kaggle · Mobile Games A/B Testing – Cookie Cats](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing)。
- **原始出处**：DataCamp project 184（Cookie Cats），数据来自 Tactile Entertainment 的真实 A/B 实验。
- **声明**：本仓库作者没有采集这些数据，只是复用一个公开的二次数据副本。数据权利属于原权利人；本仓库的 MIT 许可证只覆盖自写的代码与文档，不覆盖或重新许可原始数据。

参考仓库根目录另有 `cookie_cats_original_order.csv`、`notebook.ipynb` 等文件；本仓库**只使用 `cookie_cats.csv` 做分析**，不复用参考 notebook 的代码。2026-12-26 查阅时参考仓库根目录没有 LICENSE 文件，GitHub API 的 `license` 字段为 `null`，因此这里不把参考仓库的代码当作可复用代码。

## 固定版本校验

以下校验值是对实际落盘的 `cookie_cats.csv` 重新计算得到的，可复核：

| 项目 | 值 |
|---|---|
| 文件大小 | 2,707,297 字节 |
| SHA-256 | `5ab54d761fbddcd50de7b88e4eaf7837cba4569474f50c043a4d17ee342c46bd` |
| 数据行数（不含表头） | 90,189 |
| 列数 | 5 |
| 下载日期 | 2026-12-26 |

PowerShell 复核：

```powershell
Get-FileHash -Algorithm SHA256 .\data\cookie_cats.csv
(Import-Csv .\data\cookie_cats.csv).Count
```

Python 复核：

```python
import hashlib
from pathlib import Path

p = Path("data/cookie_cats.csv")
print(hashlib.sha256(p.read_bytes()).hexdigest())
print(sum(1 for _ in p.open(encoding="utf-8")) - 1)
```

## 字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `userid` | int | 玩家 ID，一行一名玩家，应当是唯一键 |
| `version` | str | 分组：`gate_30` = 对照组（首门在第 30 关）；`gate_40` = 实验组（首门移到第 40 关） |
| `sum_gamerounds` | int | 安装后前 14 天的游戏局数，≥ 0，重尾分布 |
| `retention_1` | bool | 安装后第 1 天是否回来（次日留存） |
| `retention_7` | bool | 安装后第 7 天是否回来（7 日留存） |

以上为清单给出的口径定义；实际数据类型、缺失、取值范围和分组人数在 `reports/01_data_audit.md` 中逐项核验。
