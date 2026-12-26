# Cookie Cats 手游关卡 A/B 测试分析

**把首个「体力门」从第 30 关移到第 40 关，对玩家留存有没有影响？** 用 90,189 名玩家的随机对照实验数据做完整 A/B 分析：数据审计与 SRM、双比例 z 检验、卡方交叉验证、95% CI、效应量、10,000 次 bootstrap、Bonferroni 校正、重尾局数敏感性分析，最后落到每 10 万新玩家的业务影响与「保持 Lv30」的决策建议。

> **个人项目 · 开源项目复现与改进**。参考 [DataCamp project 184](https://www.datacamp.com/projects/184) 与 [ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats](https://github.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats) 的实现思路；**代码与文档全部自写**，只复用公开 CSV，不直接搬运参考 notebook 代码。数据来自 Tactile Entertainment 的真实 A/B 实验，不是本人采集。

**状态：项目全部完成（阶段 0–7）：** 分析、报告、图表、notebook 与测试全部交付；个人简历条目与面试准备材料单独保存在本地工作区（未放入公开仓库）。

[完整报告](reports/ab_test_report.md) · [可执行 notebook](notebooks/01_ab_test_analysis.ipynb) · [指标口径字典](docs/metric_definitions.md) · [数据与校验](data/README.md) · [业务建议与局限](reports/05_business_recommendations.md)

## 结论速览（30 秒）

- **7 日留存显著下降（核心结论）**：`gate_30` 19.0201% → `gate_40` 18.2000%，绝对差 **−0.8201pp**（95% CI **−1.3282 ~ −0.3121pp**），z=3.1644，**p=0.001554**；Bonferroni 校正（m=2，α′=0.025）后 p=0.003108 **仍显著**。卡方 χ²=10.0132、Newcombe CI、10,000 次 bootstrap 百分位 CI [−1.3313, −0.3166]pp 全部一致。→ **`gate_40` 更差**。
- **1 日留存未发现显著差异**：44.8188% → 44.2283%，−0.5905pp，95% CI [−1.2392, +0.0582]pp（跨 0），p=0.07441，校正后 p=0.14882。→ 措辞是「**未发现显著差异**」，不是「没有差异」/「没有影响」。
- **局数没有稳健的显著差异**：`sum_gamerounds` 均值 51.87、中位数 16、最大 **49,854** 局；全量双侧 Mann-Whitney U **p=0.05021**（未达 0.05），秩双列 r=−0.007527（随机优势仅 49.62%）。剔除 >1000 局（116 人）后 p=0.0440、全样本 top 0.5%（451 人）p=0.0361、组内 top 0.5% p=0.0490——只是边界越过 0.05，效应量仍约 −0.008，**边界且不稳健**；均值差（−1.1575 局）95% CI [−4.0454, +1.0090] 跨 0，0 局占比 p=0.1686 不显著。
- **SRM 被标红但轻微失衡**：分组 **44,700 vs 45,489**，差 789 人（0.8748pp），50/50 卡方拟合优度 **χ²(1)=6.9024，p=0.008608**；Cohen's w=0.008748 很小。不删人不重分组，记入局限并复核分流/埋点。
- **业务换算与建议**：保持 Lv30 相对 Lv40，每 10 万新玩家约**多留住 820 名 7 日留存用户**（95% CI 约 **312–1,328 人**；相对 `gate_40`，−4.31% 的 7 日 lift）。→ **建议保持首关体力门在 Lv30**；在无收入数据、轻微 SRM 与绝对效应不大的前提下，用「证据支持」而非绝对因果断言。

| Primary outcome | gate_30（对照） | gate_40（实验） | 绝对差（实验−对照） | 95% CI（Wald） | z | 双侧 p | Bonferroni p |
|---|---:|---:|---:|---|---:|---:|---:|
| 1 日留存 | 44.8188%（20,034/44,700） | 44.2283%（20,119/45,489） | −0.5905pp | [−1.2392, +0.0582]pp | 1.7841 | 0.07441 | 0.14882 |
| 7 日留存 | 19.0201%（8,502/44,700） | 18.2000%（8,279/45,489） | **−0.8201pp** | **[−1.3282, −0.3121]pp** | 3.1644 | **0.001554** | **0.003108** |

> 方向约定：效果量、CI、bootstrap 统一按 `gate_40 − gate_30`（负 = 实验组更低）。`proportions_ztest([c30,c40],[n30,n40])` 的 z 方向是 `gate_30 − gate_40`（正值 = 对照组更高），符号相反但结论同一。清单里的正值 CI 是把方向换成对照−实验的同一区间。

## 关键图表

### 图 2 · 两组留存率与 Wilson 95% CI

![两组留存率与 Wilson 95% CI](figures/02_retention_with_ci.png)

*各组的率 ± 单组 Wilson 95% 误差棒（描述用，不是差值 CI）；差值与检验见上图。1 日 44.82% vs 44.23%，7 日 19.02% vs 18.20%。*

### 图 3 · 10,000 次 bootstrap 的留存率差分布

![bootstrap 留存率差分布](figures/03_bootstrap_diff.png)

*每次按组内原样本量有放回重采样，固定 `default_rng(42)`；二分类下用 `Binomial(n, p_hat)` 与逐条 case resampling 同分布。左：1 日 CI 跨 0；右：7 日 CI 不含 0，与解析 z/Wald 一致。*

### 图 4 · `sum_gamerounds` 重尾分布与异常点

![sum_gamerounds 分布](figures/04_gamerounds_distribution.png)

*A：全量直方图截到 0–100 局（展示 77,804 人/86.27%，>100 的 12,385 人未显示，最大值 49,854 已标注）；B：分组箱线图 symlog 纵轴，灰点为箱线图离群点、红点为 >1000 局的 116 人重点诊断。*

### 图 1 · 分组均衡 / SRM

![分组人数与 SRM](figures/01_group_balance_srm.png)

*实柱 = 观测人数（44,700 vs 45,489）；黑虚线 = 50/50 期望 45,094.5 人；χ²(1)=6.90，p=0.0086，轻微失衡。*

更多结果：[阶段 1 审计](reports/01_data_audit.md) · [阶段 2 描述统计](reports/02_descriptive_stats.md) · [阶段 3 主检验](reports/03_retention_tests.md) · [阶段 4 局数](reports/04_gamerounds_tests.md) · [阶段 5 业务/局限](reports/05_business_recommendations.md) · [全部结果 JSON](reports/tables/)。

## 业务影响与决策建议

- **每 10 万新玩家**：`gate_30` 7 日留存 19,020.13 人，`gate_40` 18,200.00 人；保持 Lv30 相对 Lv40 约**多留住 820.13 人**（Wald 95% CI **312.10–1,328.16**；bootstrap 316.64–1,331.34）。这是留存人头数的算术外推，**不是收入/利润预测**。
- **建议**：默认保持 Lv30，不把 Lv40 作为默认上线方案；7 日留存显著变差、1 日无确认收益、局数无稳健提升、0 局占比不显著、没有正面信号可抵消损害。若业务坚持评估 Lv40，先复核分流/埋点，再做预注册新实验（固定窗口、加收入/付费/卸载等护栏）；检测 0.5pp 的 7 日差异在同基线、α=.05、80% power 下约需 **191,481 人**（约当前 2.1 倍）。1 日检验对 0.59pp 的功效仅约 43%——不显著 ≠ 等价。
- **主要局限**：只有 2 个留存指标与局数，**没有付费/收入/ARPU/退款/卸载数据**；实验时间、时长、季节与外部环境未知；公开二次数据无法审计原始随机化/埋点；**SRM 轻微失衡且无随机化日志/基线协变量可诊断**；局数截尾敏感与探索性切分不能当确认证据；统计显著≠业务巨大，单个游戏/单次改动外推有限。完整列表与 MDE/power 表见[业务建议报告](reports/05_business_recommendations.md)。

## 相对参考实现的改进

按复现清单对引导式参考实现的梳理，本项目补齐了「能跑通」之外的统计严谨性与可复现性：

| 维度 | 引导式参考实现（据复现清单） | 本项目改进 |
|---|---|---|
| Bootstrap 与检验 | 500 次 bootstrap，只看差值>0 概率 | **10,000 次** + 固定 seed=42 + 百分位 CI + 双比例 z + 卡方交叉验证 |
| 分组均衡 | 未做 SRM | 50/50 卡方 χ²=6.9024，p=.008608；报 Cohen's w、标准化残差与份额 Wilson CI，写入局限 |
| 效应量与 CI | 未报效应量/正式 CI | 绝对差 pp、相对 lift、Cohen's h、Cramér's V、Wald/Newcombe CI、Cramér's V；Hedges g；秩双列 r + bootstrap CI |
| 多重比较 | 两个留存指标分别看 | 预先指定 2 个 primary outcomes，Bonferroni α′=.025；校正前后结论不变 |
| 重尾局数 | 只看图，未处理极值 | 均值+中位数/四分位；MWU U + r + CI；Welch/bootstrap 均值差；>1000、top 0.5% 两种阈值敏感性；0 局检验；活跃子集标为 post-hoc |
| 业务与局限 | 引导式结论 | 每 10 万 820 人换算、建议/局限三段、MDE/power/样本量规划、SRM 与无收入数据写清 |

完整改进表与逐项数字见[完整报告第 7 节](reports/ab_test_report.md#7-相对参考实现的改进与交付)。

## 快速开始（3 行，PowerShell，项目根目录）

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.run_all
```

- Python 3.11+；本机实测 Python 3.12.0、pandas 3.1.2、numpy 2.5.5、scipy 1.18.1、statsmodels 0.15.0、matplotlib 3.11.2、seaborn 0.13.2、jupyter 1.1.1；全部版本固定在 [`requirements.txt`](requirements.txt)。Linux/macOS 将 `.venv\Scripts\python.exe` 换成 `.venv/bin/python`。
- 第三行从固定 CSV 重建 5 个结果 JSON 与 4 张图（约 20 秒，不联网、不改数据）；回归测试：`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`（12 tests）。
- **已执行的 notebook**：[`notebooks/01_ab_test_analysis.ipynb`](notebooks/01_ab_test_analysis.ipynb)（已从新内核 Restart & Run All，13 个代码单元、0 error/0 stderr，输出表格与 4 张图；在 VS Code/Jupyter 选择本项目的 `.venv` 即可重新运行）。notebook 是复核层，`src.run_all` 是权威重建层。

## 仓库结构

```text
cookie-cats-ab-test-analysis/
├── README.md                  # 本页：亮点数字、关键图、复现、来源与致谢
├── LICENSE                    # MIT（只覆盖自写代码与文档，不覆盖原始数据）
├── requirements.txt           # pip freeze 锁定（112 行）
├── .gitignore / .gitattributes # 忽略本地环境；禁止 CSV 换行转换以保 SHA-256
├── data/
│   ├── cookie_cats.csv        # 2,707,297 字节，90,189 行；固定 commit ad75e91
│   └── README.md              # 来源、字段、SHA-256、许可说明
├── notebooks/
│   └── 01_ab_test_analysis.ipynb # 从头执行；审计→描述→主检验→局数→业务→结论
├── src/
│   ├── load_data.py           # 读数据、SHA-256 校验、结构/取值合法性审计
│   ├── stats_tests.py         # SRM、Wilson、z、卡方、差值 CI、Cohen's h、bootstrap、Bonferroni、MWU、Welch
│   ├── descriptive_stats.py   # 阶段 2 描述统计
│   ├── retention_tests.py     # 阶段 3 留存主检验汇总
│   ├── gamerounds_tests.py    # 阶段 4 重尾/异常值敏感性/0 局/探索子集
│   ├── business_impact.py     # 阶段 5 每 N 人换算、MDE/power/样本量规划
│   ├── make_figures.py        # 4 张图（固定布局；只有 jitter 用 seed，不改统计值）
│   └── run_all.py             # 一键重建全部 JSON 与图
├── tests/test_analysis.py     # 12 个单元测试（关键数字、方向、确定性、一致断言）
├── figures/                   # 01_group_balance_srm / 02_retention_with_ci / 03_bootstrap_diff / 04_gamerounds_distribution
├── reports/
│   ├── ab_test_report.md      # 完整报告：问题→审计(SRM)→方法→结果→建议→局限
│   ├── 01_data_audit.md … 05_business_recommendations.md
│   └── tables/phase1…phase5*.json # 机器可读的完整精度结果
└── docs/metric_definitions.md # 口径字典：指标、方向、公式、方法选择表
```

## 数据来源与许可

- **主数据** [`data/cookie_cats.csv`](data/cookie_cats.csv)：来自 [ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats](https://github.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats) 固定 commit `ad75e91cd0d5a6e6ca2197e4d8f2ed65a2994e54` 的 raw 文件；同源 [Kaggle · Mobile Games A/B Testing – Cookie Cats](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing)、DataCamp project 184（Tactile Entertainment 真实实验）。
- **校验**：大小 2,707,297 字节；**SHA-256** `5ab54d761fbddcd50de7b88e4eaf7837cba4569474f50c043a4d17ee342c46bd`；90,189 行数据；`load_data()` 默认校验。下载/复核命令与字段见 [`data/README.md`](data/README.md)。
- **许可**：参考仓库根目录没有 LICENSE 文件（2026-12-26 查 GitHub API `license=null`）。本仓库的 [MIT LICENSE](LICENSE) **只覆盖自写的代码与文档，不覆盖或重新许可原始数据**；数据权利归原权利人，本项目不是原创数据、不代表 Tactile Entertainment/DataCamp/ryanschaub 官方。本仓库未复用参考 notebook 代码。

## 环境与可复现性说明

- 所有数字由自己实跑得到：数据审计 10 项检查全通过；bootstrap 用 `numpy.random.default_rng(42)`，`src.run_all` 两次运行输出确定性一致；脚本内含 `z²=χ²`、p 值一致、`U40+U30=n40×n30`、bootstrap 观测值匹配等断言；12 个 `unittest` 全通过。完整精度以 [`reports/tables/`](reports/tables/) 的 JSON 为准，报告是四舍五入后的叙述。
- Bootstrap 只用于 CI 交叉验证/稳健性；双侧 p 值以解析 z 检验为准。单组 Wilson CI 是描述性误差棒，不是差值 CI。
- 本机安装时曾遇 `pip` 依赖解析卡住，实际使用 `uv`（PyPI 的 uv 轮子）从同一份 `requirements.txt` 的包版本环境安装；`requirements.txt` 由 `.venv` 中 `pip freeze` 生成。普通网络环境按上面三行即可复现；若你的 pip 也慢，可等价改用 `uv pip install -r requirements.txt`。
- **致谢**：Tactile Entertainment（Cookie Cats 实验与数据）、DataCamp project 184、Kaggle 数据集维护者、ryanschaub 的公开实现思路；所有分析代码与文档为本项目自写，以 MIT 发布。
