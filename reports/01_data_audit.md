# 数据审计与实验有效性检查

> 项目：Cookie Cats 手游关卡 A/B 测试分析 · 阶段 1
> 审计对象：`data/cookie_cats.csv`（固定 commit `ad75e91` 的公开副本）
> 运行环境：Python 3.12.0、pandas 3.1.2、numpy 2.5.5、scipy 1.18.1

## 1. 结论先行

- **结构与取值全部通过**：90,189 行 × 5 列；无缺失、无重复 `userid`、无整行重复；`version` 只有 `gate_30` / `gate_40`，两个 `retention_*` 是 bool，`sum_gamerounds` 是 ≥ 0 的整数。
- **分组人数**：`gate_30`（对照）44,700 人（49.5626%），`gate_40`（实验）45,489 人（50.4374%），两组相差 **789 人**，占比之差 **0.8748pp**。
- **SRM 检查被标红**：以设计比例 50/50 做卡方拟合优度检验，χ² = **6.9024**，df = 1，**p = 0.008608 < 0.05**。样本比例偏离 50/50 统计显著，但绝对幅度小（两组各相对 50% 偏离约 0.4374pp）。
- **处理方式**：把它记为实验有效性警示与结论局限，**不删除玩家、不重新分组**；主分析仍使用全部 90,189 名玩家的观测分组。是否影响主结论要结合阶段 3 的效应量、置信区间与稳健性一起判断（见第 5 节）。

## 2. 数据身份与结构

数据来源与许可说明见 [`data/README.md`](../data/README.md)。实际落盘文件身份：

| 项目 | 实测值 |
|---|---|
| 路径 | `data/cookie_cats.csv` |
| 字节数 | 2,707,297 |
| SHA-256 | `5ab54d761fbddcd50de7b88e4eaf7837cba4569474f50c043a4d17ee342c46bd` |
| 行数 × 列数 | **90,189 × 5** |
| 列顺序 | `userid`, `version`, `sum_gamerounds`, `retention_1`, `retention_7` |

脚本 `src/load_data.py` 在读取时默认校验 SHA-256；哈希不符会直接报错，避免拿错数据版本还对账。

### 2.1 前 5 行

|  | userid | version | sum_gamerounds | retention_1 | retention_7 |
|---|---:|---|---:|---|---|
| 0 | 116 | gate_30 | 3 | False | False |
| 1 | 337 | gate_30 | 38 | True | False |
| 2 | 377 | gate_40 | 165 | True | False |
| 3 | 483 | gate_40 | 1 | False | False |
| 4 | 488 | gate_40 | 179 | True | True |

### 2.2 类型与缺失

| 字段 | dtype | 缺失数 | 审计判断 |
|---|---|---:|---|
| `userid` | int64 | 0 | 整数；唯一键 |
| `version` | str | 0 | 只有两个合法水平 |
| `sum_gamerounds` | int64 | 0 | ≥ 0 的整数 |
| `retention_1` | bool | 0 | True = 安装后第 1 天回来；False = 未回来 |
| `retention_7` | bool | 0 | True = 安装后第 7 天回来；False = 未回来 |

总缺失数 0。`retention_1`：True 40,153 / False 50,036；`retention_7`：True 16,781 / False 73,408。布尔列没有第三种取值。

## 3. 逐项校验结果

所有校验由 `src/load_data.py::audit_data` 计算，结果保存在
[`reports/tables/phase1_data_audit.json`](tables/phase1_data_audit.json)：

| 校验 | 结果 | 证据 |
|---|---|---|
| 形状 = 90,189 × 5 | 通过 | `shape.rows=90189`, `shape.columns=5` |
| 列名与顺序 | 通过 | 与预期 5 列完全一致 |
| 无缺失值 | 通过 | 5 列缺失均为 0 |
| `userid` 为整数且唯一 | 通过 | `nunique=90189`；重复 `userid` 行数 0；整行重复 0 |
| `version` 只有两类 | 通过 | 观测水平仅 `gate_30`、`gate_40` |
| `retention_1` / `retention_7` 为 bool | 通过 | 两列 dtype 均为 `bool` |
| `sum_gamerounds` 为非负整数 | 通过 | dtype `int64`；最小值 0、最大值 49,854；负值 0 个、非整数 0 个 |

初看数值范围时已能看到 `sum_gamerounds` 的重尾：0 局的有 3,994 人，>1000 局的有 116 人，最大值是 `userid=6390605`（`gate_30`）的 **49,854** 局。它仍是合法的整数记录，阶段 2 再描述分布，阶段 4 专门做异常值敏感性；阶段 1 不删除它。

## 4. 分组样本量与 SRM

### 4.1 观测人数

| 组别 | 角色 | 人数 | 观测占比 | 50/50 下的期望人数 | 观测 − 期望 |
|---|---|---:|---:|---:|---:|
| `gate_30` | 对照：首门在第 30 关 | 44,700 | 49.5626% | 45,094.5 | −394.5 |
| `gate_40` | 实验：首门移到第 40 关 | 45,489 | 50.4374% | 45,094.5 | +394.5 |
| 合计 | — | 90,189 | 100% | 90,189 | 0 |

**SRM**（Sample Ratio Mismatch）检验的是「实际分组比例是否符合设计比例」，不是留存差异检验：

- H0(SRM)：真实分配比例为 50/50。
- H1(SRM)：真实分配比例不是 50/50（双边卡方拟合优度检验）。
- 统计量：χ² = Σ(O−E)²/E = 6.9024，df = 2 − 1 = 1。
- p 值：**0.008608**。在 α = 0.05 下拒绝 50/50；即观测到的 789 人差距不太像单纯的随机波动（但并非不可能）。
- 幅度：两组占比之差 = **0.8748pp**（50.4374% − 49.5626%）；相对 50%，`gate_30` 低 0.4374pp、`gate_40` 高 0.4374pp。按总样本 90,189 计，两组各偏离期望约 394.5 人。

> 数值复核：`scipy.stats.chisquare([44700, 45489])` 返回 `statistic=6.9024…`, `pvalue=0.0086079…`，与本仓库脚本一致。

### 4.2 怎么解释这个失衡

1. **它不是「结论已被推翻」**：SRM 只说明分配比例偏离 50/50，本身不告诉我们哪组留存更高，也不直接给出效应大小的偏倚。p=0.0086 是在「真正 50/50」假设下出现这么大偏离的概率约 0.86%，属于「意外但不至于不可思议」的水平。
2. **它也不能被悄悄忽略**：显著 SRM 提示随机化实现、分流或埋点/日志环节可能有问题，或者只是偶然。公开数据只有一列 `version`，没有分配时间、设备、地区等基线变量，也没有随机化日志，因此**仅凭这份 CSV 无法判断原因是随机波动还是流程问题**。
3. **不做事后补救**：不按结果删玩家、不挑子集「凑平」、不重新贴分组标签；这些会引入选择偏倚。主分析保留全部 90,189 行、按原始 `version` 分组。审计报告、最终报告和简历都明确写出 SRM 轻微失衡。
4. **对后续解读的影响**：它降低「随机化完全成立」的确定性。阶段 3 会用预先指定的双比例 z 检验、95% CI、效应量与 bootstrap 交叉验证看 7 日差异是否稳健；如果主结果稳健且效应量有业务意义，结论表述为「证据支持 gate_30 更好」，并保留 SRM 局限；若结果在显著性边缘，SRM 会进一步削弱因果结论。**无论主结果如何，都不把「轻微失衡」写成「没有问题」。**

## 5. 预先写下的分析假设与口径

以下口径在看主检验结果之前确定，后续报告不临时改变。

| 项目 | 设定 |
|---|---|
| 实验单位 | 安装时的玩家，一行一个 `userid`，无重复；按首次安装时的 `version` 分组 |
| 对照 / 实验 | `gate_30` = 对照；`gate_40` = 实验（`gate_40` 更晚遇到首个体力门） |
| 两个 primary outcomes | `retention_1`、`retention_7`（两者都要正式检验，不挑显著的报） |
| 主假设（每个 outcome） | H0: p_30 = p_40；H1: p_30 ≠ p_40（双侧） |
| 效应方向 | 绝对差 = p_40 − p_30，单位 **pp**（百分点）；负值表示实验组更低；相对 lift = (p_40 − p_30) / p_30 |
| 显著性水平 | 每个检验双侧 α = 0.05；两个 primary outcomes 做 Bonferroni 校正，α′ = 0.05 / 2 = **0.025**；同时报告未校正 p 值 |
| 分析人群 | 全部 90,189 名玩家；无缺失，不需插补；不因 `sum_gamerounds` 极值排除任何玩家（异常值处理仅用于局数指标的敏感性分析） |
| 主检验 | 双比例 z 检验（pooled，H0 下合并比例估标准误）；2×2 Pearson 卡方 `correction=False` 做交叉验证；两比例差 95% CI；绝对差、相对 lift、Cohen's h |
| 稳健性 | 10,000 次 bootstrap（固定种子 `np.random.default_rng(42)`），百分位 CI 与解析法对账 |
| 行为指标 | `sum_gamerounds` 为次要的计数指标，右偏重尾：同时报均值/中位数/分位数，Mann-Whitney U 双侧；全量 vs 剔除 >1000 局及 top 0.5% 的敏感性；不把它当 primary outcome |
| SRM | 独立的实验有效性诊断（50/50 卡方拟合优度），不占两个 primary outcome 的 Bonferroni 家族；发现问题写入局限 |

## 6. 复现方式

在项目根目录执行（Windows PowerShell）：

```powershell
.\.venv\Scripts\python.exe src\load_data.py --json-out reports\tables\phase1_data_audit.json
```

或在 Python 中直接调用同一套函数：

```python
from src.load_data import load_data, audit_data

df = load_data()              # 读入并校验 SHA-256
audit = audit_data(df)        # 结构、取值合法性、分组人数、SRM
print(audit["shape"])                      # 90189 x 5
print(audit["version"]["counts"])          # gate_30 44700, gate_40 45489
print(audit["srm"]["chi2"], audit["srm"]["p_value"])  # 6.9024..., 0.008607...
print(audit["all_checks_passed"])          # True
```

最小独立复核 SRM：

```python
from scipy.stats import chisquare
chisquare([44700, 45489])  # statistic=6.9024049496, pvalue=0.0086079878
```

审计脚本的 `checks` 全部为 `True` 时进程退出码为 0；任一检查失败会列出失败项并以非零退出。
