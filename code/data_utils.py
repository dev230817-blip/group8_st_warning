"""Shared, auditable readers and security-code identity mapping for module 2."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
TABLES = ROOT / 'results' / 'tables'
A_MARKETS = {'1', '4', '16', '32', '64'}
FINANCIAL = ['fi_profitability', 'fi_solvency', 'fi_operating',
             'fi_cashflow', 'fi_growth', 'fi_risk']
BS_FIELDS = {
    'A001100000': 'raw_current_assets', 'A002100000': 'raw_current_liabilities',
    'A001000000': 'raw_total_assets', 'A002000000': 'raw_total_liabilities',
    'A003105000': 'raw_undistributed_profit', 'A003103000': 'raw_surplus_reserve',
}
IS_FIELDS = {
    'B001101000': 'raw_operating_revenue', 'B001000000': 'raw_profit_before_tax',
    'B001211000': 'raw_finance_expense', 'B002000000': 'raw_net_profit',
}


def read_raw(name, usecols=None):
    path = RAW / f'{name}.csv'
    if name != 'st_records':
        d = pd.read_csv(path, dtype=str, encoding='utf-8-sig', usecols=usecols)
    else:
        # Only the final, free-text Content field is malformed. Parse the first
        # eight quoted cells exactly; retain all the remaining text and newlines.
        text = path.read_text(encoding='utf-8-sig')
        lines = text.splitlines(keepends=True)
        header = next(csv.reader([lines[0]]))
        records = re.split(r'(?m)(?=^"\d{6}",)', ''.join(lines[1:]))
        rows = []
        for record in records:
            if not record.strip():
                continue
            cells, pos = [], 0
            for _ in range(8):
                m = re.match(r'"((?:[^"]|"")*)",', record[pos:])
                if not m:
                    raise ValueError(f'Malformed ST key fields near {record[:90]!r}')
                cells.append(m.group(1).replace('""', '"'))
                pos += m.end()
            rows.append(cells + [record[pos:].strip().removeprefix('"').removesuffix('"')])
        d = pd.DataFrame(rows, columns=header)
        if usecols is not None:
            d = d[usecols]
    if 'Stkcd' in d:
        d['Stkcd'] = d.Stkcd.str.strip().str.zfill(6)
        if not d.Stkcd.str.fullmatch(r'\d{6}').all():
            raise ValueError(f'{name}: invalid stock code')
    return d


def write_csv(d, name, directory=TABLES):
    directory.mkdir(parents=True, exist_ok=True)
    d.to_csv(directory / name, index=False, encoding='utf-8-sig', float_format='%.12g')


def write_json(value, name, directory=TABLES):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                           default=str, allow_nan=False), encoding='utf-8')


def build_identity(company, profitability, monthly=None):
    """Only FormerCode links are merged; Crcd (A/B cross-codes) is never merged.

    Union-find supports reciprocal FormerCode entries. Canonical code is a join
    identifier, not a claim that it was the tradable ticker in every past year.
    Actual source/trading codes are retained separately in all deliverables.
    """
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        if parent[a] != a:
            parent[a] = find(parent[a])
        return parent[a]

    edges = []
    monthly_groups = {} if monthly is None else dict(tuple(monthly.groupby('Stkcd')))
    for row in company.itertuples():
        find(row.Stkcd)
        for old in re.findall(r'(?<!\d)\d{6}(?!\d)', str(row.FormerCode)):
            # FormerCode can also describe an absorbed security. Securities
            # trading simultaneously for whole months must remain distinct.
            overlap_months = []
            if old in monthly_groups and row.Stkcd in monthly_groups:
                x = monthly_groups[old].merge(monthly_groups[row.Stkcd], on='Trdmnt', suffixes=('_old', '_new'))
                for v in x.itertuples():
                    try:
                        overlap = max(int(v.Opndt_old), int(v.Opndt_new)) <= min(int(v.Clsdt_old), int(v.Clsdt_new))
                    except (ValueError, TypeError):
                        overlap = True
                    if overlap:
                        overlap_months.append(v.Trdmnt)
            if overlap_months:
                edges.append({'old_code': old, 'reported_code': row.Stkcd,
                              'accepted_same_security': False, 'reason': 'overlapping_trading_intervals',
                              'overlap_months': ';'.join(overlap_months)})
                continue
            a, b = find(old), find(row.Stkcd)
            if a != b:
                parent[a] = b
            edges.append({'old_code': old, 'reported_code': row.Stkcd,
                          'accepted_same_security': True, 'reason': 'former_code_without_overlapping_trading',
                          'overlap_months': ''})
    groups = {}
    for code in list(parent):
        groups.setdefault(find(code), []).append(code)
    counts = profitability.Stkcd.value_counts().to_dict()
    ci = company.set_index('Stkcd')

    def rank(code):
        if code not in ci.index:
            return (counts.get(code, 0), 0, '', code)
        r = ci.loc[code]
        return (counts.get(code, 0), int(r.Statco == 'A'), str(r.Listdt), code)

    mapping = {}
    for codes in groups.values():
        chosen = max(codes, key=rank)
        mapping.update({code: chosen for code in codes})
    return mapping, pd.DataFrame(edges)


def annual_trading_codes(annual, mapping):
    a = canonicalize(annual, mapping)
    a['year'] = pd.to_numeric(a.Trdynt).astype(int)
    a['close_order'] = a.Clsdt.fillna('00-00')
    a = a.sort_values(['Stkcd', 'year', 'close_order', 'source_Stkcd'])
    return a.drop_duplicates(['Stkcd', 'year'], keep='last')


def deduplicate_financial(d, annual_codes, company, audit=None, table=''):
    """Prefer the actually traded year-end code over retrospective successor
    backfills. Every discarded alias row is recorded, including value conflicts.
    """
    d = d.copy()
    if 'year' not in d:
        d['year'] = pd.to_datetime(d.Accper).dt.year
    if not d.duplicated(['Stkcd', 'year']).any():
        return d
    preferred = annual_codes.set_index(['Stkcd', 'year']).source_Stkcd
    idx = pd.MultiIndex.from_frame(d[['Stkcd', 'year']])
    d['_preferred'] = d.source_Stkcd.to_numpy() == preferred.reindex(idx).to_numpy()
    listing = pd.to_datetime(d.source_Stkcd.map(company.set_index('Stkcd').Listdt), errors='coerce')
    d['_already_listed_at_year_end'] = listing.le(pd.to_datetime(d.Accper))
    d['_regular_report'] = d.Source.eq('0') if 'Source' in d else True
    d = d.sort_values(['Stkcd','year','_preferred','_regular_report','_already_listed_at_year_end','source_Stkcd'])
    kept = d.drop_duplicates(['Stkcd','year'], keep='last')
    removed = d.loc[~d.index.isin(kept.index)]
    if audit is not None:
        for r in removed.itertuples():
            k = kept.loc[kept.Stkcd.eq(r.Stkcd)&kept.year.eq(r.year)].iloc[0]
            audit.append({'table': table, 'Stkcd':r.Stkcd,'year':int(r.year),
                          'kept_source_code':k.source_Stkcd,'removed_source_code':r.source_Stkcd,
                          'reason':'prefer_historically_traded_year_end_code_then_regular_report'})
    return kept.drop(columns=['_preferred','_regular_report','_already_listed_at_year_end'])


def canonicalize(d, mapping):
    d = d.copy()
    d['source_Stkcd'] = d.Stkcd
    d['Stkcd'] = d.Stkcd.map(mapping).fillna(d.Stkcd)
    return d


def numeric(d, cols):
    for col in cols:
        d[col] = pd.to_numeric(d[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    return d


def first_listing_evidence(company, monthly, mapping):
    c = canonicalize(company[['Stkcd', 'Listdt']], mapping)
    c['evidence_date'] = pd.to_datetime(c.Listdt, errors='coerce')
    m = canonicalize(monthly.loc[monthly.Markettype.isin(A_MARKETS),
                                ['Stkcd', 'Trdmnt', 'Opndt']], mapping)
    day = pd.to_numeric(m.Opndt, errors='coerce')
    # A recorded trading day proves the security was listed by that date.
    m['evidence_date'] = pd.to_datetime(m.Trdmnt + '-' + day.astype('Int64').astype(str).str.zfill(2),
                                      errors='coerce')
    a = pd.concat([c[['Stkcd', 'evidence_date']], m[['Stkcd', 'evidence_date']]])
    return a.groupby('Stkcd').evidence_date.min()


def correction_info(series, cutoff):
    all_dates = series.fillna('').str.findall(r'\d{4}-\d{2}-\d{2}')
    latest = pd.to_datetime(all_dates.map(lambda a: max(a) if a else None), errors='coerce')
    return latest, latest.ge(cutoff)


def hash_file(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def parse_des(name):
    text = (RAW / 'docs' / f'{name}_DES.txt').read_text(encoding='utf-8-sig')
    rows = {}
    for line in text.splitlines():
        m = re.match(r'^(\w+)\s*\[([^\]]+)\]\s*-\s*(.*)', line)
        if m:
            rows[m.group(1)] = {'meaning': m.group(2), 'definition': m.group(3)}
    return rows
