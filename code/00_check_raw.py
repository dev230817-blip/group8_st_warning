#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模块1 交付检查脚本：清点 data/raw/ 下 12 个 CSV 是否齐全。

用法（在 group8_st_warning/ 根目录下运行）：
    python code/00_check_raw.py              # 默认检查 ./data/raw
    python code/00_check_raw.py D:/xxx/raw   # 或指定 raw 目录

输出：每个文件的行数、年份范围、股票代码情况；缺失文件清单；docs/ 字段说明清点。
CSMAR 导出的 CSV 常见多行表头（中文名 / 英文字段名 / 单位），脚本会自动定位
包含 Stkcd 的那一行作为表头，不要求手工修改原始文件。
"""
import csv
import glob
import os
import re
import sys
import warnings

import pandas as pd

# (文件名, 候选日期/年份列, CSMAR 表说明)
EXPECTED = [
    ("st_records.csv",       ["Execudt", "Annoudt"],      "特殊处理变动文件（特别处理与特别转让）"),
    ("fi_solvency.csv",      ["Accper"],                  "财务指标分析 FI_T1 偿债能力"),
    ("fi_profitability.csv", ["Accper"],                  "财务指标分析 FI_T5 盈利能力"),
    ("fi_operating.csv",     ["Accper"],                  "财务指标分析 FI_T4 经营能力"),
    ("fi_cashflow.csv",      ["Accper"],                  "财务指标分析 FI_T6 现金流分析"),
    ("fi_growth.csv",        ["Accper"],                  "财务指标分析 FI_T8 发展能力"),
    ("fi_risk.csv",          ["Accper"],                  "财务指标分析 FI_T7 风险水平"),
    ("balance_sheet.csv",    ["Accper"],                  "FS_Combas 资产负债表"),
    ("income_statement.csv", ["Accper"],                  "FS_Comins 利润表"),
    ("annual_returns.csv",   ["Trdynt", "Year"],          "TRD_Year 年个股回报率"),
    ("monthly_returns.csv",  ["Trdmnt", "Month"],         "TRD_Mnth 月个股回报率"),
    ("company_info.csv",     ["Listdt", "Rptdt"],         "TRD_Co 公司文件"),
]


def detect_encoding(path):
    """按 BOM / UTF-8 试探判定编码，失败则退回 gb18030（CSMAR 常见编码都覆盖）。"""
    with open(path, "rb") as f:
        head = f.read(4)
    if head.startswith(b"\xff\xfe") or head.startswith(b"\xfe\xff"):
        return "utf-16"
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            f.read(1 << 20)  # 先读 1MB 试试
        return "utf-8-sig"
    except UnicodeDecodeError:
        return "gb18030"


def _read_csv_tolerant(path, enc):
    """CSMAR 偶有“单元格内含未转义双引号/换行”的导出缺陷（如 st_records.Content），
    标准 CSV 解析会报错。这里按“新记录行”聚合续行，前 n-1 列按 "," 切分，
    最后一列取剩余整段，尽可能把数据完整读出来。"""
    with open(path, encoding=enc, newline="") as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    hidx = next(i for i, l in enumerate(lines[:6]) if "Stkcd" in l or "证券代码" in l)
    header = [h.strip().strip('"') for h in next(csv.reader([lines[hidx]]))]
    start_pat = re.compile(r'^\s*"?\d{6}"?,')
    recs, cur = [], None
    for l in lines[hidx + 1:]:
        if start_pat.match(l):
            if cur is not None:
                recs.append(cur)
            cur = l
        else:
            cur = (cur or "") + l  # 续行（单元格内换行）
    if cur is not None:
        recs.append(cur)
    n = len(header)
    rows = []
    for r in recs:
        parts = r.split('","', n - 1)  # 最后一列兜底吃下剩余全部
        if len(parts) == n:
            first = parts[0].lstrip().lstrip('"')
            last = parts[-1].rstrip('"')
            rows.append([first] + parts[1:n - 1] + [last])
        else:
            try:
                rows.append(next(csv.reader([r])))
            except Exception:
                pass
    return pd.DataFrame(rows, columns=header)


def load_csmar_csv(path):
    """读取 CSMAR 导出 CSV：自动定位含 Stkcd/证券代码 的表头行。"""
    enc = detect_encoding(path)
    head = pd.read_csv(path, header=None, nrows=6, encoding=enc, dtype=str)
    hidx = 0
    # 优先找英文字段行（Stkcd），找不到再退到中文表头行（证券代码）
    for key in ("stkcd", "证券代码"):
        hit = None
        for i in range(len(head)):
            cells = head.iloc[i].astype(str).str.strip().str.lower()
            if (cells == key).any():
                hit = i
                break
        if hit is not None:
            hidx = hit
            break
    try:
        df = pd.read_csv(path, header=hidx, dtype=str, encoding=enc, low_memory=False)
    except pd.errors.ParserError:
        df = _read_csv_tolerant(path, enc)  # 未转义引号等导出缺陷的兜底
    df = df.dropna(how="all")  # CSMAR 多行表头里常有全空的“单位”行，去掉
    return df


def year_range(df, date_cols):
    """从候选列中找到可解析日期的列，返回 (最小年, 最大年, 列名)。"""
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    for cand in date_cols:
        if cand.lower() in cols_lower:
            c = cols_lower[cand.lower()]
            s = pd.to_datetime(df[c], errors="coerce")
            if s.notna().any():
                return int(s.dt.year.min()), int(s.dt.year.max()), c
    # 兜底：任何列里能解析出 1990–2030 的年份（只抽样前 2000 行，避免大文件慢）
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sample = df.head(2000)
        for c in sample.columns:
            if str(c).strip().lower() in ("stkcd", "证券代码"):
                continue
            s = pd.to_datetime(sample[c].astype(str), errors="coerce")
            if s.notna().mean() > 0.5:
                yr = s.dt.year
                if yr.min() >= 1990 and yr.max() <= 2030:
                    return int(yr.min()), int(yr.max()), c
    return None


def inspect(path):
    df = load_csmar_csv(path)
    n = len(df)
    stk_col = None
    for c in df.columns:
        if str(c).strip().lower() in ("stkcd", "证券代码"):
            stk_col = c
            break
    code_info = ""
    if stk_col is not None:
        codes = df[stk_col].astype(str).str.strip()
        bad = codes[codes.str.len() != 6].nunique()
        code_info = f"股票代码 {codes.nunique()} 家"
        if bad:
            code_info += f"（注意：{bad} 个代码不是 6 位，可能丢了前导 0 → 是否用 Excel 打开过？）"
    return n, df, stk_col, code_info


def main():
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "raw")
    if not os.path.isdir(raw_dir):
        print(f"[错误] 找不到目录：{raw_dir}")
        sys.exit(1)

    print(f"检查目录：{os.path.abspath(raw_dir)}\n")
    missing = []
    for fname, date_cols, desc in EXPECTED:
        path = os.path.join(raw_dir, fname)
        if not os.path.isfile(path):
            missing.append(fname)
            print(f"  [缺失] {fname:<22} <- {desc}")
            continue
        try:
            n, df, stk_col, code_info = inspect(path)
            yr = year_range(df, date_cols)
            yr_txt = f"{yr[0]}–{yr[1]}" if yr else "未识别年份列"
            print(f"  [OK]   {fname:<22} 行数={n:<8} 年份={yr_txt:<10} {code_info}")
        except Exception as e:  # 读取失败也要指出
            print(f"  [错误] {fname:<22} 读取失败：{type(e).__name__}: {e}")

    # docs 字段说明清点
    docs_dir = os.path.join(raw_dir, "docs")
    docs = []
    if os.path.isdir(docs_dir):
        docs = [os.path.basename(p) for p in glob.glob(os.path.join(docs_dir, "*"))]
    print(f"\n字段说明 docs/：{len(docs)} 个文件" + (f" —— {', '.join(sorted(docs)[:20])}" if docs else "（还没有，记得每张表放一份 DES）"))

    # 额外：monthly_returns 是否还有分批原始文件
    chunks = sorted(glob.glob(os.path.join(raw_dir, "monthly_returns_*_*.csv")))
    if chunks:
        print(f"发现月度收益分批原始文件 {len(chunks)} 个（保留在 raw 即可，拼接留给 01_clean.py）")

    if missing:
        print(f"\n结论：还缺 {len(missing)} 个文件 → {', '.join(missing)}")
        sys.exit(1)
    print("\n结论：12 个 CSV 全部就位。可以把上面的行数/年份范围发群里了。")


if __name__ == "__main__":
    main()
