# 小组8：A股上市公司ST风险预警

《人工智能与商业分析》期末小组作业（选题一）。项目使用国泰安 CSMAR 数据库中的 A 股上市公司数据，用第 `t` 年年报在 `t+1` 年 5 月 1 日预测未来一年是否新被 ST 或 \*ST，比较多数类、Altman Z-score、逻辑回归与随机森林的效果，并把预测结果落到银行授信阈值和基金剔除高风险股回测两个业务场景里。

最终提交截止时间：**2027年1月17日 20:00（北京时间）**。

## 数据来源与范围

- 数据来源：国泰安 CSMAR 数据库（交大校园网下载，下载日期 2026-12-16）。
- 原始文件放在 `data/raw/`，不做任何修改；字段说明在 `data/raw/docs/`，清单见 [data/README.md](data/README.md)。仓库中未托管 `data/raw/*.csv` 原始数据文件，后续模块（模块 3、4）可直接使用仓库内已清洗好的 `data/` 成品文件；如需从头重跑 `01_clean.py`，请先将组内共享的 CSMAR 原始 CSV 放入 `data/raw/`。
- 样本范围：2010–2023 年 A 股非金融上市公司定期合并年报。清洗后主面板共 **45,321** 条公司—年度记录（5,426 家公司，正例 841 条，占 1.86%）；另保留含 36 条观察期中途退市/断档样本的完整打分集 `data/prediction_universe.csv.gz`（45,357 条）。
- 清洗步骤和标签规则见 [docs/数据清洗与标签规则.md](docs/数据清洗与标签规则.md)。

## 目录结构

```text
group8_st_warning/
├── data/
│   ├── raw/                         # 模块1：CSMAR 原始 CSV 与字段说明（只读）
│   ├── panel.csv                    # 模块2：清洗后的主面板（45,321 行 × 124 列）
│   ├── prediction_universe.csv.gz   # 模块2：完整打分集（45,357 行，含 36 条中途退市/断档样本）
│   ├── panel_unwinsorized.csv.gz    # 模块2：未缩尾版本，供稳健性对照
│   └── monthly_returns_clean.csv    # 模块2：清洗后的月度收益率（706,401 行，供回测）
├── docs/
│   ├── cleaning_config.json         # 清洗参数配置
│   └── 数据清洗与标签规则.md          # 样本筛选、标签定义与清洗说明
├── code/
│   ├── data_utils.py                # 原始文件读取与代码变更映射
│   ├── 01_clean.py                  # 模块2：数据清洗、构建标签、变量筛选与缩尾
│   ├── 02_eda.py                    # 模块2：EDA 图表与描述统计
│   ├── test_cleaning.py             # 模块2：16 项边界与防泄露测试
│   ├── 03_models.py                 # 模块3：基准模型与机器学习建模（待编写）
│   └── 04_decision.py               # 模块4：授信阈值与组合回测（待编写）
├── results/
│   ├── figures/                     # 报告用图（PNG + SVG）
│   └── tables/                      # 样本统计、变量说明、特征名单与核查表
├── report/                          # 报告写作素材与最终 PDF
├── requirements.txt                 # Python 依赖清单
└── README.md
```

## 运行环境

- 实测环境：Python 3.13.12（兼容 Python 3.11+），代码全部使用相对路径，中文字体自动适配 Windows / macOS / Linux。
- 安装依赖：

```bash
pip install -r requirements.txt
```

## 运行步骤

在 `group8_st_warning/` 目录下按顺序执行：

```bash
python code/01_clean.py       # 生成清洗面板、月收益表与核查表（约 4–5 分钟）
python code/test_cleaning.py  # 运行 16 项边界与防泄露测试（不到 1 秒）
python code/02_eda.py         # 生成 4 组 EDA 图表与报告素材（约 5 秒）
# 模块 3、4 完成后补充：
# python code/03_models.py    # 训练模型，生成 results/predictions.csv 与指标表
# python code/04_decision.py  # 决策阈值、组合回测与敏感性分析
```

> 说明：`01_clean.py` 需要读取 70 多万行月度收益率并核对全量原始文件哈希，运行 4–5 分钟属于正常情况，不是程序卡死。随机种子统一设为 `42`。

## 模块 2 主要输出

- **面板与回测数据**：`data/panel.csv`、`data/prediction_universe.csv.gz`、`data/monthly_returns_clean.csv`
- **变量与样本表**：`results/tables/variables.csv`、`results/tables/annual_sample_summary.csv`、`results/tables/model_feature_columns.json`
- **4 组 EDA 图（`results/figures/`）**：
  1. `eda_annual_samples_and_warning_rate.png`：各年样本量与未来新 ST/\*ST 比例（含 2020 年底退市新规节点）
  2. `eda_train_financial_group_comparison.png`：2010–2016 训练期 8 个关键财务指标分组箱线图
  3. `eda_training_feature_correlations.png`：训练期 20 个代表性特征的相关性热力图
  4. `eda_training_missingness.png`：候选财务指标在训练期缺失率最高的 20 项
- **报告写作底稿**：`report/模块2_EDA素材.md`、`report/第6章_局限性素材.md`

## 分工与复现

- 模块 2（清洗、标签与 EDA）已完成，给后续模块的接入说明见组内协作文档《模块2_交接说明.md》。
- 其余分工见组内协作文档《任务分工与进度.md》。最终提交前须由另一位组员在自己电脑上按本 README 从零跑通，并在报告末尾如实说明分工和 AI 工具使用情况。
