"""Quick checks requested on 2026-12-17. Does not alter raw data."""
import json
import numpy as np
import pandas as pd

from data_utils import (A_MARKETS, BS_FIELDS, IS_FIELDS, ROOT, TABLES,
                        annual_trading_codes, build_identity, canonicalize, correction_info, deduplicate_financial,
                        first_listing_evidence, read_raw, write_csv, write_json)


def main():
    p = read_raw('fi_profitability')
    c = read_raw('company_info')
    m = read_raw('monthly_returns')
    a = read_raw('annual_returns')
    st = read_raw('st_records')
    mapping, edges = build_identity(c, p, m)
    write_csv(edges, 'code_mapping_edges.csv')
    aliases = pd.DataFrame([{'source_code': k, 'Stkcd': v} for k, v in sorted(mapping.items())])
    write_csv(aliases, 'code_mapping.csv')
    p = canonicalize(p, mapping)
    p['year'] = pd.to_datetime(p.Accper).dt.year
    p = p[p.year.between(2010, 2023)].copy()
    p['prediction_date'] = pd.to_datetime((p.year + 1).astype(str) + '-05-01')
    listing = first_listing_evidence(c, m, mapping)
    p['listing_evidence_date'] = p.Stkcd.map(listing)
    p['listed_at_prediction'] = p.listing_evidence_date.lt(p.prediction_date)
    ci = canonicalize(c, mapping).sort_values(['Stkcd', 'Listdt']).drop_duplicates('Stkcd', keep='last').set_index('Stkcd')
    p['market_type_company'] = p.Stkcd.map(ci.Markettype)

    bs = canonicalize(read_raw('balance_sheet', ['Stkcd', 'Accper', 'IfCorrect', 'DeclareDate'] + list(BS_FIELDS)), mapping)
    ins = canonicalize(read_raw('income_statement', ['Stkcd', 'Accper', 'IfCorrect', 'DeclareDate'] + list(IS_FIELDS)), mapping)
    for d in (bs, ins):
        d['year'] = pd.to_datetime(d.Accper).dt.year
    annual = annual_trading_codes(a, mapping)
    bs = deduplicate_financial(bs, annual, c)
    ins = deduplicate_financial(ins, annual, c)
    annual = annual[annual.Yarkettype.isin(A_MARKETS)].copy()
    annual['close_order'] = annual.Clsdt.fillna('00-00')
    annual = annual.sort_values(['Stkcd', 'year', 'close_order']).drop_duplicates(['Stkcd', 'year'], keep='last')
    ipo = p[p.Source.eq('1')].copy()
    for name, frame, fields in [('bs', bs, list(BS_FIELDS)), ('income', ins, list(IS_FIELDS))]:
        if frame.duplicated(['Stkcd', 'year']).any():
            raise ValueError(f'{name}: duplicate mapped financial keys')
        frame = frame.copy()
        frame[f'{name}_present'] = True
        frame[f'{name}_raw_complete'] = frame[fields].apply(pd.to_numeric, errors='coerce').notna().all(axis=1)
        ipo = ipo.merge(frame[['Stkcd', 'year', f'{name}_present', f'{name}_raw_complete']], on=['Stkcd', 'year'], how='left', validate='many_to_one')
    annual['annual_present'] = True
    annual['marketcap_complete'] = pd.to_numeric(annual.Ysmvttl, errors='coerce').notna()
    ipo = ipo.merge(annual[['Stkcd', 'year', 'annual_present', 'marketcap_complete']], on=['Stkcd', 'year'], how='left', validate='many_to_one')
    ipo['all_three_tables'] = ipo[['bs_present', 'income_present', 'annual_present']].eq(True).all(axis=1)
    ipo['all_raw_fields_complete'] = ipo[['bs_raw_complete', 'income_raw_complete', 'marketcap_complete']].eq(True).all(axis=1)
    valid_ipo = ipo.listed_at_prediction & ipo.market_type_company.isin(A_MARKETS)
    ipo_summary = {
        'Source1_2010_2023': len(ipo),
        'listed_at_prediction': int(ipo.listed_at_prediction.sum()),
        'listed_and_Ashare': int(valid_ipo.sum()),
        'listed_and_all_three_tables': int((ipo.listed_at_prediction & ipo.all_three_tables).sum()),
        'listed_Ashare_and_all_three_tables': int((valid_ipo & ipo.all_three_tables).sum()),
        'listed_Ashare_and_all_raw_fields_complete': int((valid_ipo & ipo.all_raw_fields_complete).sum()),
    }
    write_csv(ipo, 'quick_ipo_9760.csv')

    industry = p[['Stkcd', 'source_Stkcd', 'year', 'Source', 'Indcd', 'Indcd1', 'market_type_company', 'listed_at_prediction']].copy()
    industry['company_Nnindcd'] = industry.Stkcd.map(ci.Nnindcd)
    industry['annual_industry'] = industry.Indcd.fillna(industry.Indcd1)
    industry['annual_is_J'] = industry.annual_industry.str.startswith('J').astype('boolean')
    industry['company_is_J'] = industry.company_Nnindcd.str.startswith('J').astype('boolean')
    comparable = industry.annual_industry.notna() & industry.company_Nnindcd.notna()
    mismatch = comparable & industry.annual_is_J.ne(industry.company_is_J).fillna(False)
    relevant = industry.Source.eq('0') & industry.listed_at_prediction & industry.market_type_company.isin(A_MARKETS)
    write_csv(industry.loc[mismatch], 'quick_industry_J_disagreements.csv')
    industry_summary = {'rows_comparable': int(comparable.sum()), 'J_disagreement_rows': int(mismatch.sum()),
                        'J_disagreement_companies': int(industry.loc[mismatch, 'Stkcd'].nunique()),
                        'relevant_Source0_J_disagreement_rows': int((mismatch & relevant).sum()),
                        'relevant_Source0_J_disagreement_companies': int(industry.loc[mismatch & relevant, 'Stkcd'].nunique()),
                        'both_annual_fields_missing': int(industry.annual_industry.isna().sum())}

    rows = []
    ast = canonicalize(st, mapping)
    ast['ann'] = pd.to_datetime(ast.Annoudt)
    for year in range(2011, 2025):
        may = m.loc[m.Trdmnt.eq(f'{year}-05') & m.Markettype.isin(A_MARKETS)]
        day = pd.to_numeric(may.Opndt, errors='coerce').min()
        first = pd.Timestamp(year, 5, int(day))
        start = pd.Timestamp(year, 5, 1)
        gap = ast.ann.ge(start) & ast.ann.lt(first)
        new = ast.Chgtype.isin(['AB', 'AD'])
        rows.append({'prediction_year': year, 'first_observed_Ashare_trading_day': first.date(),
                     'all_transition_announcements_before_first_trade': int(gap.sum()),
                     'AB_AD_announcements_before_first_trade': int((gap & new).sum()),
                     'AB_AD_announcements_on_first_trade_day': int((ast.ann.eq(first) & new).sum())})
    holiday = pd.DataFrame(rows)
    write_csv(holiday, 'quick_may_holiday_announcements.csv')
    holiday_events = ast.loc[ast.index.isin(pd.concat([ast.loc[ast.ann.ge(pd.Timestamp(r['prediction_year'],5,1)) & ast.ann.lt(pd.Timestamp(r['first_observed_Ashare_trading_day']))] for r in rows]).index)]
    write_csv(holiday_events.drop(columns=['Content']), 'quick_may_holiday_event_details.csv')

    corrections = []
    for name, frame in [('balance_sheet', bs), ('income_statement', ins)]:
        q = frame[frame.year.between(2010,2023)].copy()
        cutoff = pd.to_datetime((q.year+1).astype(str) + '-05-01')
        latest, late = correction_info(q.DeclareDate, cutoff)
        corrections.append({'table': name, 'raw_company_year_rows_2010_2023': len(q),
                            'has_correction_date': int(latest.notna().sum()),
                            'correction_on_or_after_prediction': int(late.sum()),
                            'fraction_of_raw_rows': float(late.mean())})
    write_csv(pd.DataFrame(corrections), 'quick_corrections_raw.csv')
    duplicate_rows = []
    for name in ['fi_profitability','fi_solvency','fi_operating','fi_cashflow','fi_growth','fi_risk']:
        d = canonicalize(read_raw(name), mapping)
        duplicate_rows.append({'table':name, 'mapped_duplicate_company_year_rows':int(d.duplicated(['Stkcd','Accper'],keep=False).sum())})
    mm = canonicalize(m, mapping)
    md = mm[mm.duplicated(['Stkcd','Trdmnt'],keep=False)].copy()
    write_csv(md[['Stkcd','source_Stkcd','Trdmnt','Opndt','Clsdt','Mretwd','Ndaytrd']], 'quick_mapped_month_duplicates.csv')
    summary = {'ipo':ipo_summary, 'ipo_main_decision':'Source0_only' if ipo_summary['listed_Ashare_and_all_three_tables'] < 20 else 'review_IPO_coverage',
               'industry':industry_summary, 'holiday_new_warning_count':int(holiday.AB_AD_announcements_before_first_trade.sum()),
               'holiday_all_transition_count':int(holiday.all_transition_announcements_before_first_trade.sum()),
               'raw_corrections':corrections, 'mapped_financial_duplicates':duplicate_rows,
               'mapped_month_duplicate_rows':len(md), 'mapped_month_duplicate_groups':len(md[['Stkcd','Trdmnt']].drop_duplicates()),
               'identity_mapping_edges':len(edges), 'unique_canonical_entities':len(set(mapping.values()))}
    write_json(summary, 'quick_audit_summary.json')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
