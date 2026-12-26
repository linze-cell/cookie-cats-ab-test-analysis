# Cookie Cats 手游关卡 A/B 测试分析

> **个人项目 · 开源项目复现与改进**。参考 [DataCamp project 184](https://www.datacamp.com/projects/184) 与 [ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats](https://github.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats) 的实现思路，代码与文档全部自写；不直接搬运参考 notebook 的代码。

**状态：进行中（阶段 0–5 已完成）** —— 90,189 行无缺失、`userid` 唯一；分组 44,700 vs 45,489，SRM 卡方 p=0.0086（轻微失衡，已记入局限）。主检验完成：**7 日留存 19.02% → 18.20%（−0.8201pp，z=3.1644，p=0.001554，95% CI −1.3282~−0.3121pp）显著下降，Bonferroni 校正后仍显著；1 日留存 44.82% → 44.23%（−0.5905pp，p=0.07441，CI 跨 0）未发现显著差异**。10,000 次 bootstrap（seed=42）、卡方、Wald/Newcombe CI 交叉验证一致。局数：均值 51.87、中位数 16、最大 49,854；全量 Mann-Whitney U 双侧 p=0.05021，截尾后 p=0.036~0.049 但秩效应量仅约 −0.008，信号边界且不稳健；均值差与 0 局占比均不显著。业务换算：保持 Lv30 相对 Lv40 每 10 万新玩家约多留住 **820 名 7 日留存用户**（95% CI 约 312–1,328），**建议维持 Lv30**；MDE/功效与局限见阶段 5 报告。完整报告、notebook、docs、README 定稿与简历将按清单继续补齐，本页亮点数字以自己实跑结果为准。

## 项目问题

Cookie Cats 是一款手游。实验把首个「体力门」从第 30 关（`gate_30`，对照）移到第 40 关（`gate_40`，实验），想回答：**门槛后移对玩家留存有没有影响？** 公开数据共 90,189 名玩家、5 列。本项目不是「能跑通就行」，重点是统计严谨（SRM、正式假设检验、置信区间、效应量、多重比较、异常值敏感性）与可落地的业务结论。

## 数据来源

- 主数据 [`data/cookie_cats.csv`](data/cookie_cats.csv) 来自参考仓库的固定 commit `ad75e91`，同源于 Kaggle 数据集与 DataCamp project 184；数据不是本人采集的。
- 文件大小 2,707,297 字节，SHA-256 `5ab54d761fbddcd50de7b88e4eaf7837cba4569474f50c043a4d17ee342c46bd`，90,189 行数据。
- 字段、下载地址、校验方法与许可说明见 [`data/README.md`](data/README.md)。
- 参考仓库没有 LICENSE 文件；本仓库的 [MIT LICENSE](LICENSE) **只覆盖自写的代码与文档**，不主张对原始数据的版权。

## 计划产出

- [x] 阶段 0：立项、目录、虚拟环境、数据来源与校验
- [x] 阶段 1：数据审计与 SRM 检查（[审计报告](reports/01_data_audit.md)）
- [x] 阶段 2：描述统计与可视化（[描述统计报告](reports/02_descriptive_stats.md)）
- [x] 阶段 3：留存主检验（z 检验、卡方、CI、效应量、bootstrap、Bonferroni）（[主检验报告](reports/03_retention_tests.md)）
- [x] 阶段 4：局数指标、异常值敏感性与 Mann-Whitney U（[局数分析报告](reports/04_gamerounds_tests.md)）
- [x] 阶段 5：业务建议与局限（[业务建议报告](reports/05_business_recommendations.md)）
- [ ] 阶段 6：完整报告、notebook、README 定稿与验收
- [ ] 阶段 7：简历与面试准备

## 目录结构

```text
cookie-cats-ab-test-analysis/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   ├── cookie_cats.csv
│   └── README.md
├── notebooks/
│   └── 01_ab_test_analysis.ipynb
├── src/
│   ├── load_data.py
│   └── stats_tests.py
├── figures/
│   ├── 01_group_balance_srm.png
│   ├── 02_retention_with_ci.png
│   ├── 03_bootstrap_diff.png
│   └── 04_gamerounds_distribution.png
├── reports/
│   ├── 01_data_audit.md
│   └── ab_test_report.md
└── docs/
    └── metric_definitions.md
```

（带文件的目录会随阶段推进逐步补齐。）

## 环境

Python 3.11+；依赖见 [`requirements.txt`](requirements.txt)。快速开始：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 致谢与许可

- 数据：Tactile Entertainment 的 Cookie Cats 真实 A/B 实验；DataCamp project 184；Kaggle `yufengsui/mobile-games-ab-testing`；参考实现来自 ryanschaub。
- 本仓库代码与文档为自写，以 MIT 许可发布；原始数据不在 MIT 许可范围内。
