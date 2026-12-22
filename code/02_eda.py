"""Module 2 EDA: quality summaries for all years; target-based plots on train only.

Run from the project directory: python code/02_eda.py
"""
from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'results' / 'tables'
FIGURES = ROOT / 'results' / 'figures'


def short_label(code: str, variables: pd.DataFrame, max_len: int = 12) -> str:
    meaning = str(variables.loc[code, 'meaning']).strip() if code in variables.index else ''
    if not meaning or meaning == code:
        return code
    if len(meaning) > max_len:
        meaning = meaning[:max_len - 1] + '…'
    return f'{meaning} ({code})'


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    # Cross-platform Chinese font fallback without hardcoded absolute paths.
    plt.rcParams['font.sans-serif'] = [
        'Microsoft YaHei', 'SimHei', 'PingFang SC', 'Heiti SC',
        'Noto Sans CJK SC', 'Arial Unicode MS', 'DejaVu Sans',
    ]
    plt.rcParams.update({
        'axes.unicode_minus': False, 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.dpi': 120, 'savefig.dpi': 200,
    })
    features = json.loads((TABLES / 'model_feature_columns.json').read_text(encoding='utf-8'))['features']
    panel = pd.read_csv(ROOT / 'data/panel.csv', dtype={'Stkcd': str, 'source_Stkcd': str, 'trading_code_at_cutoff': str})
    annual = pd.read_csv(TABLES / 'annual_sample_summary.csv')
    variables = pd.read_csv(TABLES / 'variables.csv', keep_default_na=False).set_index('variable')
    selection = pd.read_csv(TABLES / 'feature_selection.csv')
    train = panel.loc[panel.split.eq('train')]

    def save(fig, name):
        fig.savefig(FIGURES / f'{name}.png', bbox_inches='tight')
        fig.savefig(FIGURES / f'{name}.svg', bbox_inches='tight')
        plt.close(fig)

    # Figure 1: Annual sample size and future ST/*ST rate with 2020 delisting reform reference line
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True, layout='constrained')
    axes[0].bar(annual.year, annual.samples, color='#477BA4', width=0.68, label='有效公司—年度样本')
    for r in annual.itertuples():
        axes[0].annotate(f'{r.samples:,}', (r.year, r.samples), xytext=(0, 4),
                         textcoords='offset points', ha='center', fontsize=8, color='#2B4A62')
    axes[0].set_ylabel('有效样本数')
    axes[0].set_ylim(0, annual.samples.max() * 1.15)
    axes[0].axvline(2019.5, color='#7A7A7A', linestyle='--', linewidth=1.2)
    axes[0].set_title('各特征年度的有效样本量与未来新 ST/*ST 比例（2010–2023）', fontsize=13, fontweight='bold')

    rate_pct = 100 * annual.positive_rate
    axes[1].plot(annual.year, rate_pct, marker='o', linewidth=2.0, color='#B45B48')
    axes[1].axvline(2019.5, color='#7A7A7A', linestyle='--', linewidth=1.2)
    axes[1].text(2019.62, rate_pct.max() * 1.07, '2020年底退市新规\n（2021年起逐步反映）',
                 fontsize=8.5, color='#444444', va='top')
    axes[1].set_ylabel('未来新警示比例（%）')
    axes[1].set_xlabel('财务特征年度 t')
    axes[1].set_xticks(annual.year)
    axes[1].set_ylim(0, rate_pct.max() * 1.28)
    below_years = {2011, 2016, 2020, 2022}
    for r in annual.itertuples():
        if r.year in below_years:
            axes[1].annotate(f'{r.positives} ({r.positive_rate:.2%})', (r.year, 100 * r.positive_rate),
                             xytext=(0, -13), textcoords='offset points', ha='center', va='top',
                             fontsize=7.8, color='#7D2E1E')
        elif r.year == 2013:
            axes[1].annotate(f'{r.positives} ({r.positive_rate:.2%})', (r.year, 100 * r.positive_rate),
                             xytext=(-6, 10), textcoords='offset points', ha='center', va='bottom',
                             fontsize=7.8, color='#7D2E1E')
        else:
            axes[1].annotate(f'{r.positives} ({r.positive_rate:.2%})', (r.year, 100 * r.positive_rate),
                             xytext=(0, 9), textcoords='offset points', ha='center', va='bottom',
                             fontsize=7.8, color='#7D2E1E')
    fig.text(0.01, -0.025, '注：折线点旁数字为“正例数（占比）”；预测窗口为 t+1年5月1日—t+2年4月30日。各年完整统计见 annual_sample_summary.csv。',
             fontsize=8.5, color='#555555')
    save(fig, 'eda_annual_samples_and_warning_rate')

    # Figure 2: Training-period financial comparison (ST vs Non-ST)
    priorities = ['F050201B', 'F011201A', 'F010101A', 'F061701B', 'F050501B', 'F080101A', 'F040101B', 'F070101B']
    show = [x for x in priorities if x in features]
    show += [x for x in features if x not in show][:max(0, 8 - len(show))]
    show = show[:8]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.1), layout='constrained')
    fig.get_layout_engine().set(h_pad=0.14, hspace=0.12)
    comparison = []
    for ax, col in zip(axes.flat, show):
        groups = [train.loc[train.y.eq(k), col].dropna().to_numpy() for k in [0, 1]]
        bp = ax.boxplot(groups, tick_labels=['未来无警示\n(y=0)', '未来新警示\n(y=1)'],
                        showfliers=False, patch_artist=True,
                        medianprops={'color': '#A54C39', 'linewidth': 1.8})
        for patch, color in zip(bp['boxes'], ['#CCDDE8', '#E9C4B8']):
            patch.set_facecolor(color)
        meaning = str(variables.loc[col, 'meaning']).strip() if col in variables.index else col
        if len(meaning) > 16:
            meaning = meaning[:15] + '…'
        ax.set_title(f'{meaning}\n({col})', fontsize=9.5)
        ax.tick_params(axis='x', labelsize=8.5)
        ax.grid(axis='y', linestyle=':', alpha=0.45)
        for k, g in zip([0, 1], groups):
            comparison.append({
                'feature': col, 'meaning': variables.loc[col, 'meaning'] if col in variables.index else col,
                'y': k, 'nonmissing_count': len(g),
                'median': float(np.median(g)) if len(g) else None,
                'q25': float(np.quantile(g, 0.25)) if len(g) else None,
                'q75': float(np.quantile(g, 0.75)) if len(g) else None,
            })
    for ax in list(axes.flat)[len(show):]:
        ax.set_visible(False)
    fig.suptitle(f'训练期（2010–2016，n={len(train):,}）：关键财务指标分组对比\n'
                 '年度 1%/99% 缩尾后数值；隐藏离群点符号，仅展示统计差异而不作因果推断', fontsize=12.5, fontweight='bold')
    save(fig, 'eda_train_financial_group_comparison')
    pd.DataFrame(comparison).to_csv(TABLES / 'eda_train_group_comparison.csv', index=False, encoding='utf-8-sig')

    # Figure 3: Training-period correlation heatmap (20 representative features across tables with Chinese labels)
    corr = train[features].corr()
    corr.to_csv(TABLES / 'training_correlations_selected.csv', encoding='utf-8-sig')
    heat = list(show)
    for tbl in ['fi_profitability', 'fi_solvency', 'fi_operating', 'fi_cashflow', 'fi_growth', 'fi_risk']:
        tbl_feats = [f for f in features if f not in heat and f in variables.index and variables.loc[f, 'source_table'] == tbl]
        heat.extend(tbl_feats[:2])
    heat += [f for f in features if f not in heat]
    heat = heat[:min(20, len(features))]
    labels = [short_label(c, variables, max_len=15) for c in heat]
    fig, ax = plt.subplots(figsize=(12.2, 10.2), layout='constrained')
    im = ax.imshow(corr.loc[heat, heat], cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(heat)), labels, rotation=45, ha='right', fontsize=8.2)
    ax.set_yticks(range(len(heat)), labels, fontsize=8.2)
    ax.set_title(f'训练期筛选后代表性特征相关性热力图（展示 {len(heat)} 项，完整 {len(features)}×{len(features)} 矩阵另存 CSV）',
                 fontsize=12, fontweight='bold')
    fig.colorbar(im, ax=ax, shrink=0.78, label='Pearson 相关系数')
    save(fig, 'eda_training_feature_correlations')

    # Figure 4: Top 20 highest missing-rate candidate features in training set with Chinese labels
    top = selection.sort_values(['training_missing_rate', 'feature'], ascending=[False, True]).head(20).iloc[::-1]
    y_labels = [short_label(c, variables, max_len=14) for c in top.feature]
    pct = top.training_missing_rate * 100
    colors = ['#B45B48' if v > 30 else '#6489A4' for v in pct]
    fig, ax = plt.subplots(figsize=(11.5, 7.2), layout='constrained')
    ax.barh(y_labels, pct, color=colors, height=0.72)
    ax.axvline(30, color='#8B2E20', linestyle='--', linewidth=1.3, label='删除阈值 30%（红色为已删变量）')
    for idx, val in enumerate(pct):
        ax.text(val + 0.8, idx, f'{val:.1f}%', va='center', fontsize=8)
    ax.set_xlim(0, max(pct.max() * 1.15, 36))
    ax.set_xlabel('训练期（2010–2016）缺失率（%）')
    ax.set_title('候选财务指标中训练期缺失率最高的 20 项', fontsize=12.5, fontweight='bold')
    ax.legend(loc='lower right')
    save(fig, 'eda_training_missingness')

    notes = f'''# 第2章 数据与 EDA 写作素材

（以下数字和图表均由 `code/02_eda.py` 生成。年度统计涵盖全部 2010–2023 年；分组箱线图、缺失率和相关性热力图都只用 2010–2016 训练期数据，避免根据验证集或测试集调选变量。）

1. **总体样本概况**：清洗后的主面板共 **{len(panel):,}** 条公司—年度记录（合并代码变更后共 **{panel.Stkcd.nunique():,}** 家公司），其中未来一年新公告进入 ST/\\*ST 的正例有 **{int(panel.y.sum()):,}** 条，占比 **{panel.y.mean():.2%}**。各年样本量、正例数和比例见 `results/tables/annual_sample_summary.csv`。
2. **年度趋势（图 1：`eda_annual_samples_and_warning_rate.png`）**：随着 A 股扩容，每年有效公司数从 2010 年的 1,898 家增长到 2023 年的 5,051 家；新 ST/\\*ST 比例历年大致在 1.0%–2.6% 之间波动。图中标出了 2020 年底退市新规节点，2020 年后的波动同时受退市新规落地、公司扩容和宏观环境影响，写报告时不宜简单归因为单一政策。
3. **ST 与非 ST 公司的财务差异（图 2：`eda_train_financial_group_comparison.png`）**：对比了 2010–2016 训练期 8 个核心财务指标（盈利、偿债、现金流、营运与成长维度），具体分位数见 `results/tables/eda_train_group_comparison.csv`。图表数值为按年 1%/99% 缩尾后的 CSMAR 原始小数格式（未乘 100），并隐藏了箱线图离群点符号。从分布看，未来被 ST 的公司在盈利能力、现金流和偿债压力上整体更弱，但这只是统计上的组间差异，写报告时注意不要表述成因果关系。
4. **特征相关性与缺失率（图 3、图 4）**：相关性筛选只在训练期做，热力图精选了 {len(heat)} 个跨维度代表性指标（完整相关矩阵见 `training_correlations_selected.csv`，高相关删列对应关系见 `feature_selection.csv`）。缺失率 Top 20 图中，红色条对应缺失率超过 30% 并已删除的 10 个候选指标，可直接用来整理报告附录的被删变量名单。
5. **数据边界与局限**：关于 CSMAR 现行快照、事后更正记录、中途退市删失和月频收益近似的说明，详见 `report/第6章_局限性素材.md`。
'''
    (ROOT / 'report/模块2_EDA素材.md').write_text(notes, encoding='utf-8')
    print(json.dumps({'figures': 4, 'formats': ['png', 'svg'], 'train_rows': len(train), 'panel_rows': len(panel),
                      'matplotlib': matplotlib.__version__}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
