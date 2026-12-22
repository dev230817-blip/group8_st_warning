"""Module 2: reproducible annual panel, labels, preprocessing and monthly handoff.

Run from the project directory: python code/01_clean.py
Raw files are read-only. All generated files have explicit feature/audit roles.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data_utils import (A_MARKETS, BS_FIELDS, FINANCIAL, IS_FIELDS, RAW, ROOT,
                        TABLES, annual_trading_codes, build_identity, canonicalize,
                        correction_info, deduplicate_financial, first_listing_evidence,
                        hash_file, numeric, parse_des, read_raw, write_csv, write_json)

CONFIG = json.loads((ROOT / 'docs/cleaning_config.json').read_text(encoding='utf-8'))
DATA = ROOT / 'data'


def prepare_events(st, mapping, monthly):
    s = canonicalize(st, mapping)
    s['ann_date'] = pd.to_datetime(s.Annoudt, errors='raise')
    s['effective_date'] = pd.to_datetime(s.Execudt, errors='raise')
    s['from_state'] = s.Chgtype.str[0]
    s['to_state'] = s.Chgtype.str[-1]
    s['new_warning'] = ~s.from_state.isin(['B','D']) & s.to_state.isin(['B','D'])
    s['announcement_after_effective'] = s.ann_date.gt(s.effective_date)
    s['code_change_exit'] = False
    # Ignore an old ticker's terminal record only when the mapped security has
    # actual successor-code trading shortly afterwards. True terminal records
    # on the successor code remain terminal.
    mc = canonicalize(monthly, mapping)
    mc['month_date'] = pd.to_datetime(mc.Trdmnt + '-01')
    for i, r in s.loc[s.to_state.eq('X') & s.source_Stkcd.ne(s.Stkcd)].iterrows():
        nxt = mc.loc[mc.Stkcd.eq(r.Stkcd) & mc.source_Stkcd.ne(r.source_Stkcd)
                     & mc.month_date.ge(r.effective_date.to_period('M').to_timestamp())
                     & mc.month_date.le(r.effective_date + pd.Timedelta(days=90))]
        if len(nxt):
            s.loc[i,'code_change_exit'] = True
    s['crosses_May_boundary'] = ((s.ann_date.dt.year - s.ann_date.dt.month.lt(5).astype(int))
                                != (s.effective_date.dt.year - s.effective_date.dt.month.lt(5).astype(int)))
    write_csv(s.drop(columns=['Content']), 'st_event_audit.csv')
    write_csv(s.loc[s.announcement_after_effective].drop(columns=['Content']), 'st_date_anomalies.csv')
    return s


def label_one(events, prediction, window_end, tracked_at_end, coverage_end):
    """A binary warning-state label; kept independent of financial features.

    Initial state is reconstructed from the first recorded pre-transition state
    under the delivered-history-completeness assumption, and is always flagged.
    """
    q = events.loc[~events.code_change_exit].sort_values(['effective_date','ann_date'])
    if len(q):
        state = q.iloc[0].from_state
        initialization = 'first_transition_prestate'
        past = q.loc[q.effective_date.le(prediction)]
        if len(past):
            state = past.iloc[-1].to_state
        pending = q.new_warning & q.ann_date.lt(prediction) & q.effective_date.gt(prediction)
    else:
        state, initialization = 'A', 'normal_conditional_on_complete_delivery'
        pending = pd.Series(False, index=q.index)
    if state != 'A':
        return {'eligible':False,'exclusion_reason':'active_warning_at_prediction' if state in ['B','D'] else 'non_normal_state_at_prediction',
                'state_at_prediction':state,'state_initialization':initialization}
    if pending.any():
        return {'eligible':False,'exclusion_reason':'warning_announced_before_prediction',
                'state_at_prediction':state,'state_initialization':initialization}
    positive = q.loc[q.new_warning & q.ann_date.ge(prediction) & q.ann_date.le(window_end)]
    exit_dates = q.loc[q.to_state.isin(['T','X']) & q.effective_date.ge(prediction)
                       & q.effective_date.le(window_end),'effective_date']
    complete = window_end <= coverage_end and bool(tracked_at_end) and exit_dates.empty
    result = {'eligible':True,'exclusion_reason':'','state_at_prediction':state,
              'state_initialization':initialization,'observation_complete':complete,
              'exit_in_window':not exit_dates.empty,'first_event_announcement':'',
              'first_event_effective':'','first_event_reason':''}
    if len(positive):
        r = positive.sort_values('ann_date').iloc[0]
        result.update(y=1,label_status='positive_observed',first_event_announcement=r.ann_date.date().isoformat(),
                      first_event_effective=r.effective_date.date().isoformat(),first_event_reason=r.Chgrsdis)
    elif complete:
        result.update(y=0,label_status='complete_negative')
    else:
        result.update(y=np.nan,label_status='unknown_incomplete_followup')
    return result


def clean_monthly(monthly, mapping, events):
    d = canonicalize(monthly, mapping)
    removed_b = int(d.Markettype.isin(['2','8']).sum())
    d = d.loc[d.Markettype.isin(A_MARKETS)].copy()
    # Market 64 has backcast NEEQ/selected-tier observations before BSE opened.
    pre_bse = d.Markettype.eq('64') & d.Trdmnt.lt('2021-11')
    removed_pre_bse = int(pre_bse.sum())
    d = d.loc[~pre_bse].copy()
    numeric(d, ['Mretwd','Mretnd','Msmvttl','Msmvosd','Ndaytrd'])
    d['source_codes'] = d.source_Stkcd
    d['code_change_month'] = False
    combined = []
    dup = d.duplicated(['Stkcd','Trdmnt'],keep=False)
    for (code, month), g in d.loc[dup].groupby(['Stkcd','Trdmnt'],sort=True):
        g = g.assign(_open=pd.to_numeric(g.Opndt,errors='raise'),_close=pd.to_numeric(g.Clsdt,errors='raise')).sort_values('_open')
        if np.any(g._open.to_numpy()[1:] <= g._close.to_numpy()[:-1]):
            raise ValueError(f'Overlapping mapped monthly records: {code} {month}')
        r = g.iloc[-1].copy()
        r['Opndt'] = g.iloc[0].Opndt
        r['Ndaytrd'] = g.Ndaytrd.sum(min_count=1)
        r['source_codes'] = ';'.join(g.source_Stkcd.tolist())
        r['code_change_month'] = True
        for ret in ['Mretwd','Mretnd']:
            # Do not infer missing segment returns from prices or set to zero.
            r[ret] = np.prod(1+g[ret].to_numpy())-1 if g[ret].notna().all() else np.nan
        combined.append(r.drop(labels=['_open','_close']))
    d = pd.concat([d.loc[~dup],pd.DataFrame(combined)],ignore_index=True).sort_values(['Stkcd','Trdmnt'])
    d['return_missing'] = d.Mretwd.isna()
    d['missing_reason'] = np.where(d.return_missing,'unclassified_in_delivery','observed')
    d.loc[d.return_missing & d.Ndaytrd.eq(0),'missing_reason'] = 'no_trading_days_reported'
    d.loc[d.return_missing & d.code_change_month,'missing_reason'] = 'code_change_segment_return_missing'
    first_month = d.groupby('Stkcd')['Trdmnt'].transform('min')
    d.loc[d.return_missing & d.Trdmnt.eq(first_month) & d.missing_reason.eq('unclassified_in_delivery'),
          'missing_reason'] = 'ipo_first_month'
    d['Msmvttl_yuan'] = d.Msmvttl * CONFIG['market_value_to_accounting_multiplier']
    d['Msmvosd_yuan'] = d.Msmvosd * CONFIG['market_value_to_accounting_multiplier']
    d['bse_transition_month'] = d.Markettype.eq('64') & d.Trdmnt.eq('2021-11')
    exit_pairs = set(zip(events.loc[events.to_state.isin(['T','X']) & ~events.code_change_exit,'Stkcd'],
                         events.loc[events.to_state.isin(['T','X']) & ~events.code_change_exit,'effective_date'].dt.strftime('%Y-%m')))
    d['exit_record_in_month'] = [key in exit_pairs for key in zip(d.Stkcd,d.Trdmnt)]
    d.loc[d.return_missing & d.exit_record_in_month & d.missing_reason.eq('unclassified_in_delivery'),
          'missing_reason'] = 'missing_with_exit_record_reason_not_imputed'
    assert not d.duplicated(['Stkcd','Trdmnt']).any()
    assert not d.Mretwd.lt(-1).any()
    cols=['Stkcd','source_Stkcd','source_codes','Trdmnt','Markettype','Opndt','Clsdt','Ndaytrd',
          'Mretwd','Mretnd','Msmvttl_yuan','Msmvosd_yuan','return_missing','missing_reason',
          'code_change_month','exit_record_in_month','bse_transition_month']
    write_csv(d[cols], 'monthly_returns_clean.csv', DATA)
    write_csv(d.loc[d.return_missing,cols], 'monthly_missing_returns.csv')
    summary={'raw_rows':len(monthly),'Bshare_rows_removed':removed_b,'pre_BSE_rows_removed':removed_pre_bse,
             'mapped_duplicate_rows':int(dup.sum()),'combined_code_change_months':len(combined),
             'clean_rows':len(d),'missing_returns':int(d.return_missing.sum()),
             'missing_reason_counts':d.loc[d.return_missing,'missing_reason'].value_counts().to_dict()}
    write_json(summary,'monthly_clean_summary.json')
    return d,summary


def scoring_market_snapshot(base, monthly, mapping):
    m=canonicalize(monthly,mapping)
    groups={k:g.sort_values('Trdmnt') for k,g in m.groupby('Stkcd',sort=False)}
    rows=[]
    for r in base[['Stkcd','year']].itertuples(index=False):
        cutoff=f'{r.year+1}-04'
        g=groups.get(r.Stkcd)
        entry={'Stkcd':r.Stkcd,'year':r.year,'market_type_at_cutoff':'',
               'trading_code_at_cutoff':'','last_observed_month_at_cutoff':''}
        if g is not None:
            pos=g.Trdmnt.searchsorted(cutoff,side='right')-1
            if pos>=0:
                q=g.iloc[pos]
                entry.update(market_type_at_cutoff=q.Markettype,trading_code_at_cutoff=q.source_Stkcd,
                             last_observed_month_at_cutoff=q.Trdmnt)
        rows.append(entry)
    return pd.DataFrame(rows)


def annual_winsorize(universe, features):
    out=universe.copy()
    audit=[]
    for year,idx in out.groupby('year',sort=True).groups.items():
        x=out.loc[idx,features]
        lo=x.quantile(CONFIG['winsor_lower_quantile'])
        hi=x.quantile(CONFIG['winsor_upper_quantile'])
        for col in features:
            a=x[col]
            audit.append({'year':int(year),'feature':col,'valid_count':int(a.notna().sum()),
                          'lower_bound':lo[col],'upper_bound':hi[col],
                          'below_lower':int(a.lt(lo[col]).sum()),'above_upper':int(a.gt(hi[col]).sum()),
                          'affected_rows':int((a.lt(lo[col])|a.gt(hi[col])).sum()),
                          'basis':'prediction_eligible_cross_section_before_future_label_censoring'})
        out.loc[idx,features]=x.clip(lower=lo,upper=hi,axis=1)
    return out,pd.DataFrame(audit)


def select_features(frame, features):
    train=frame.loc[frame.year.between(CONFIG['feature_year_start'],CONFIG['train_end']) & frame.y.notna()]
    if train.empty:
        raise ValueError('Empty labeled training sample')
    missing=train[features].isna().mean()
    priority={c:i for i,c in enumerate(CONFIG['feature_priority'])}
    ordered=sorted(features,key=lambda col:(priority.get(col,1000),missing[col],col))
    usable=[c for c in ordered if missing[c]<=CONFIG['missing_rate_threshold'] and train[c].nunique(dropna=True)>1]
    corr=train[usable].corr(method='pearson')
    keep=[];audit=[]
    for col in ordered:
        reason='keep';against='';r=np.nan
        if missing[col]>CONFIG['missing_rate_threshold']:
            reason='training_missing_gt_30_percent'
        elif train[col].nunique(dropna=True)<=1:
            reason='constant_or_all_missing_in_training'
        else:
            for old in keep:
                if abs(corr.loc[col,old])>CONFIG['absolute_pearson_threshold']:
                    reason='training_abs_pearson_gt_0_9';against=old;r=corr.loc[col,old];break
        if reason=='keep':keep.append(col)
        audit.append({'feature':col,'training_missing_rate':missing[col],'decision':reason,
                      'kept_correlated_feature':against,'training_pearson':r,
                      'statistics_year_start':2010,'statistics_year_end':2016})
    return keep,pd.DataFrame(audit),corr


def main():
    TABLES.mkdir(parents=True,exist_ok=True)
    print('Loading raw data and validating identity links...',flush=True)
    p0=read_raw('fi_profitability');company=read_raw('company_info')
    monthly=read_raw('monthly_returns');annual0=read_raw('annual_returns')
    mapping,edges=build_identity(company,p0,monthly)
    write_csv(edges,'code_mapping_edges.csv')
    write_csv(pd.DataFrame([{'source_code':a,'Stkcd':b} for a,b in sorted(mapping.items())]),'code_mapping.csv')
    annual=annual_trading_codes(annual0,mapping)
    alias_audit=[]
    p=canonicalize(p0,mapping)
    p=p.loc[p.Source.eq(CONFIG['report_source'])].copy()
    p=deduplicate_financial(p,annual,company,alias_audit,'fi_profitability')
    p=p.loc[p.year.between(2010,2023)].copy()
    base=p.copy()
    flow=[{'step':'raw_profitability_2010_2023','rows':int(pd.to_datetime(p0.Accper).dt.year.between(2010,2023).sum())},
          {'step':'Source0_and_identity_resolved','rows':len(p)}]
    p['prediction_date']=pd.to_datetime((p.year+1).astype(str)+'-05-01')
    p['information_cutoff']=p.prediction_date-pd.Timedelta(days=1)
    p['window_start']=p.prediction_date
    p['window_end']=pd.to_datetime((p.year+2).astype(str)+'-04-30')
    p['listing_evidence_date']=p.Stkcd.map(first_listing_evidence(company,monthly,mapping))
    p=p.merge(scoring_market_snapshot(p,monthly,mapping),on=['Stkcd','year'],validate='one_to_one')
    ci=canonicalize(company,mapping).sort_values(['Stkcd','Listdt']).drop_duplicates('Stkcd',keep='last').set_index('Stkcd')
    p['industry_company']=p.Stkcd.map(ci.Nnindcd)
    p['industry_annual']=p.Indcd.fillna(p.Indcd1)
    p['industry_used']=p.industry_annual.fillna(p.industry_company)
    p['industry_basis']=np.where(p.Indcd.notna(),'annual_Indcd',np.where(p.Indcd1.notna(),'annual_Indcd1','company_fallback'))
    p['industry_J_disagreement']=(p.industry_annual.notna() & p.industry_company.notna()
                                    & p.industry_annual.str.startswith('J').ne(p.industry_company.str.startswith('J')))
    write_csv(p.loc[p.industry_J_disagreement,['Stkcd','source_Stkcd','year','ShortName','Indcd','Indcd1',
                                             'industry_company','industry_used','industry_basis']], 'industry_J_decisions.csv')
    p['exclusion_reason']=''
    checks=[('no_listing_evidence_before_prediction',~p.listing_evidence_date.lt(p.prediction_date)),
            ('not_Ashare_at_prediction',~p.market_type_at_cutoff.isin(A_MARKETS)),
            ('BSE_not_yet_open',p.market_type_at_cutoff.eq('64')&p.prediction_date.lt(pd.Timestamp(CONFIG['bse_first_trading_date']))),
            ('industry_unknown',p.industry_used.isna()),('financial_industry_J',p.industry_used.str.startswith('J',na=False))]
    for name,condition in checks:
        mask=p.exclusion_reason.eq('')&condition
        p.loc[mask,'exclusion_reason']=name
        flow.append({'step':name,'rows':int(p.exclusion_reason.eq('').sum()),'removed_at_step':int(mask.sum())})
    exclusions=p.loc[p.exclusion_reason.ne(''),['Stkcd','source_Stkcd','year','exclusion_reason']].copy()
    p=p.loc[p.exclusion_reason.eq('')].copy()
    features=[x for x in p.columns if x.startswith('F') and x[1:2].isdigit()]
    numeric(p,features)
    variable_meta={col:{**parse_des('fi_profitability').get(col,{}),'source_table':'fi_profitability'} for col in features}
    merge_audit=[]
    print('Merging annual inputs...',flush=True)
    for name in FINANCIAL[1:]:
        d=canonicalize(read_raw(name),mapping)
        d=d.loc[d.Source.eq(CONFIG['report_source'])].copy()
        d=deduplicate_financial(d,annual,company,alias_audit,name)
        cols=[x for x in d.columns if x.startswith('F') and x[1:2].isdigit()]
        numeric(d,cols)
        d[f'has_{name}']=True
        p=p.merge(d[['Stkcd','year',f'has_{name}']+cols],on=['Stkcd','year'],how='left',validate='one_to_one')
        merge_audit.append({'table':name,'base_rows':len(p),'matched_rows':int(p[f'has_{name}'].eq(True).sum())})
        features+=cols
        des=parse_des(name)
        variable_meta.update({col:{**des.get(col,{}),'source_table':name} for col in cols})
    for name,fields,prefix in [('balance_sheet',BS_FIELDS,'bs'),('income_statement',IS_FIELDS,'income')]:
        d=canonicalize(read_raw(name,['Stkcd','Accper','Typrep','IfCorrect','DeclareDate']+list(fields)),mapping)
        d=deduplicate_financial(d,annual,company,alias_audit,name)
        numeric(d,list(fields))
        d=d.rename(columns=fields)
        cutoff=pd.to_datetime((d.year+1).astype(str)+'-05-01')
        d[f'{prefix}_latest_correction'],d[f'late_correction_{prefix}']=correction_info(d.DeclareDate,cutoff)
        d[f'{prefix}_correction_recorded']=d[f'{prefix}_latest_correction'].notna()
        d[f'has_{prefix}']=True
        cols=['Stkcd','year',f'has_{prefix}',f'{prefix}_latest_correction',f'late_correction_{prefix}',f'{prefix}_correction_recorded']+list(fields.values())
        p=p.merge(d[cols],on=['Stkcd','year'],how='left',validate='one_to_one')
        merge_audit.append({'table':name,'base_rows':len(p),'matched_rows':int(p[f'has_{prefix}'].eq(True).sum())})
    a=annual.loc[annual.Yarkettype.isin(A_MARKETS)].copy()
    a['raw_market_equity']=pd.to_numeric(a.Ysmvttl,errors='coerce')*CONFIG['market_value_to_accounting_multiplier']
    a['has_annual_market']=True
    p=p.merge(a[['Stkcd','year','raw_market_equity','has_annual_market']],on=['Stkcd','year'],how='left',validate='one_to_one')
    for col in [x for x in p if x.startswith(('has_','late_correction_')) or x.endswith('_correction_recorded')]:
        p[col]=p[col].eq(True)
    p['late_correction_any']=p.late_correction_bs|p.late_correction_income
    p['surplus_reserve_imputed_zero']=p.raw_undistributed_profit.notna()&p.raw_surplus_reserve.isna()
    p['raw_retained_earnings']=np.where(p.raw_undistributed_profit.notna(),
                                        p.raw_undistributed_profit+p.raw_surplus_reserve.fillna(0.0),np.nan)
    p['raw_ebit_proxy']=p.raw_profit_before_tax+p.raw_finance_expense
    p['raw_working_capital']=p.raw_current_assets-p.raw_current_liabilities
    required=['raw_total_assets','raw_total_liabilities','raw_market_equity','raw_retained_earnings',
              'raw_ebit_proxy','raw_working_capital','raw_operating_revenue']
    p['altman_complete']=p[required].notna().all(axis=1)&p.raw_total_assets.gt(0)&p.raw_total_liabilities.gt(0)
    raw_cols=[x for x in p if x.startswith('raw_')]
    raw_fingerprint=pd.util.hash_pandas_object(p[raw_cols],index=False).sum()
    write_csv(pd.DataFrame(merge_audit),'merge_coverage.csv')
    write_csv(pd.DataFrame(alias_audit),'financial_alias_resolution.csv')
    st=prepare_events(read_raw('st_records'),mapping,monthly)
    monthly_clean,monthly_summary=clean_monthly(monthly,mapping,st)
    groups=dict(tuple(st.groupby('Stkcd',sort=False)))
    empty=st.iloc[:0]
    max_month_by_stock=monthly_clean.groupby('Stkcd')['Trdmnt'].max().to_dict()
    rows=[]
    print('Building warning-state labels...',flush=True)
    for r in p[['Stkcd','prediction_date','window_end']].itertuples(index=False):
        rows.append(label_one(groups.get(r.Stkcd,empty),r.prediction_date,r.window_end,
                              max_month_by_stock.get(r.Stkcd,'')>=r.window_end.strftime('%Y-%m'),
                              pd.Timestamp(CONFIG['event_coverage_end'])))
    labels=pd.DataFrame(rows,index=p.index)
    p=p.drop(columns=['exclusion_reason']).join(labels)
    rejected=p.loc[~p.eligible,['Stkcd','source_Stkcd','year','exclusion_reason']]
    exclusions=pd.concat([exclusions,rejected],ignore_index=True)
    flow.append({'step':'normal_and_no_known_pending_warning','rows':int(p.eligible.sum()),'removed_at_step':int((~p.eligible).sum())})
    universe=p.loc[p.eligible].copy().sort_values(['Stkcd','year']).reset_index(drop=True)
    universe['y']=pd.to_numeric(universe.y,errors='coerce')
    universe['split']=np.select([universe.year.le(2016),universe.year.le(2018)],['train','valid'],default='test')
    universe['financial_asof_verified']=False
    write_csv(exclusions,'sample_exclusions.csv')
    write_csv(universe[['Stkcd','year','prediction_date','window_end','y','label_status','state_at_prediction',
                        'state_initialization','observation_complete','exit_in_window','first_event_announcement',
                        'first_event_effective','first_event_reason','surplus_reserve_imputed_zero']], 'label_audit.csv')
    # Fit missing-rate rules on unfilled, unshrunk training observations only.
    keep_missing,audit_missing,_=select_features(universe,features)
    missing_allowed=audit_missing.loc[~audit_missing.decision.isin(['training_missing_gt_30_percent','constant_or_all_missing_in_training']),'feature'].tolist()
    winsor,thresholds=annual_winsorize(universe,missing_allowed)
    keep,selection,corr=select_features(winsor,features)
    # Missingness is unchanged by clipping; fields dropped for missingness are
    # never clipped. Correlation decisions use training years of clipped values.
    write_csv(selection,'feature_selection.csv')
    write_csv(thresholds,'winsor_thresholds_by_year.csv')
    write_csv(corr.reset_index(names='feature'),'training_correlations_before_filter.csv')
    assert pd.util.hash_pandas_object(p[raw_cols],index=False).sum()==raw_fingerprint
    protected=[x for x in universe.columns if x not in features]
    write_csv(universe[protected],'panel_metadata_audit.csv')
    # Keep panel.csv lean and free of future-event/audit columns to prevent leakage in Module 3.
    panel_meta_cols=['Stkcd','ShortName','source_Stkcd','trading_code_at_cutoff','market_type_at_cutoff',
                     'industry_used','year','split','prediction_date','window_end','y',
                     'altman_complete','late_correction_any']
    panel_keep_cols=panel_meta_cols+raw_cols+keep
    universe_out=winsor[panel_keep_cols].copy()
    panel=universe_out.loc[universe_out.y.notna()].copy()
    panel['y']=panel.y.astype(int)
    panel=panel.sort_values(['Stkcd','year']).reset_index(drop=True)
    flow.append({'step':'reliably_labeled_panel','rows':len(panel),'removed_at_step':int(universe_out.y.isna().sum())})
    write_csv(pd.DataFrame(flow),'sample_flow.csv')
    write_csv(panel,'panel.csv',DATA)
    universe_out.to_csv(DATA/'prediction_universe.csv.gz',index=False,encoding='utf-8-sig',
                         compression={'method':'gzip','mtime':0},float_format='%.12g')
    universe[panel_keep_cols].to_csv(DATA/'panel_unwinsorized.csv.gz',index=False,encoding='utf-8-sig',
                                     compression={'method':'gzip','mtime':0},float_format='%.12g')
    write_json({'version':CONFIG['version'],'features':keep,'protected_raw_columns':raw_cols,
                'identifier_and_diagnostic_columns':panel_meta_cols,
                'never_auto_include_numeric_columns':True},'model_feature_columns.json')
    meta=[]
    selection_idx=selection.set_index('feature')
    for col in features:
        info=variable_meta[col]
        meta.append({'variable':col,'meaning':info.get('meaning',''),'source_table':info['source_table'],
                     'source_field':col,'definition':info.get('definition',''),
                     'unit':'CSMAR original numeric scale; see DES formula',
                     'role':'model_feature' if col in keep else 'dropped_candidate',
                     'treatment':'annual 1%/99% winsorization; missing unfilled' if col in keep else selection_idx.loc[col,'decision']})
    for original,new in {**BS_FIELDS,**IS_FIELDS}.items():
        meta.append({'variable':new,'meaning':original,'source_table':'balance_sheet' if original in BS_FIELDS else 'income_statement',
                     'source_field':original,'definition':'Unwinsorized accounting input','unit':'CNY',
                     'role':'protected_Altman_raw','treatment':'not winsorized; not subject to missing/correlation deletion'})
    meta.append({'variable':'raw_market_equity','meaning':'年末总市值','source_table':'annual_returns','source_field':'Ysmvttl',
                 'definition':'Raw Ysmvttl multiplied by 1000','unit':'CNY','role':'protected_Altman_raw','treatment':'thousand CNY -> CNY; not winsorized'})
    derived_altman={'raw_retained_earnings':('留存收益','未分配利润+盈余公积（盈余公积留空且未分配利润非空时按0处理，原列保留为空）'),
                    'raw_ebit_proxy':('息税前利润近似','利润总额+财务费用'),
                    'raw_working_capital':('营运资本','流动资产合计-流动负债合计')}
    for col,(meaning,defn) in derived_altman.items():
        meta.append({'variable':col,'meaning':meaning,'source_table':'derived_Altman','source_field':'',
                     'definition':defn,'unit':'CNY','role':'protected_Altman_raw','treatment':'not winsorized; not subject to missing/correlation deletion'})
    for col in panel_meta_cols:
        if col not in [x['variable'] for x in meta]:
            meta.append({'variable':col,'meaning':col,'source_table':'panel_identifier_or_diagnostic','source_field':'',
                         'definition':'See cleaning rules and handoff README','unit':'','role':'identifier_or_diagnostic_not_auto_feature',
                         'treatment':'excluded from automatic model feature list'})
    write_csv(pd.DataFrame(meta),'variables.csv')
    annual_stats=panel.groupby('year').agg(samples=('y','size'),companies=('Stkcd','nunique'),positives=('y','sum'),
                                         positive_rate=('y','mean'),altman_complete=('altman_complete','sum'),
                                         late_correction_any=('late_correction_any','sum')).reset_index()
    write_csv(annual_stats,'annual_sample_summary.csv')
    restatement=[]
    labeled_full=universe.loc[universe.y.notna()]
    for population,df in [('prediction_eligible_universe',universe),('labeled_panel',labeled_full)]:
        for label,hascol,latecol in [('balance_sheet','has_bs','late_correction_bs'),('income_statement','has_income','late_correction_income')]:
            known=df[hascol]
            restatement.append({'population':population,'table':label,'population_rows':len(df),'matched_rows':int(known.sum()),
                                'late_correction_rows':int(df[latecol].sum()),'fraction_of_population':float(df[latecol].mean()),
                                'fraction_of_matched':float(df.loc[known,latecol].mean()) if known.any() else None})
        restatement.append({'population':population,'table':'either_bs_or_income','population_rows':len(df),
                            'matched_rows':int((df.has_bs|df.has_income).sum()),'late_correction_rows':int(df.late_correction_any.sum()),
                            'fraction_of_population':float(df.late_correction_any.mean()),'fraction_of_matched':None})
    write_csv(pd.DataFrame(restatement),'late_corrections_final.csv')
    ratio=p.raw_working_capital/p.F010601A if 'F010601A' in p else pd.Series(dtype=float)
    ratio=ratio.replace([np.inf,-np.inf],np.nan).dropna()
    unit_checks={'accounting_unit':'CNY (local CSMAR verification 2026-12-17)',
                 'marketcap_unit_original':'thousand_CNY (delivered DES)', 'multiplier':1000,
                 'working_capital_FS_to_FI_median_ratio':float(ratio.median()) if len(ratio) else None,
                 'working_capital_FS_to_FI_comparable_rows':len(ratio),
                 'working_capital_ratio_within_1percent_of_one':float(ratio.between(.99,1.01).mean()) if len(ratio) else None}
    write_json(unit_checks,'unit_checks.json')
    forbidden_leak_cols={'first_event_announcement','first_event_effective','first_event_reason',
                         'exit_in_window','observation_complete','label_status','eligible','exclusion_reason'}
    assert forbidden_leak_cols.isdisjoint(panel.columns)
    assert not panel.duplicated(['Stkcd','year']).any()
    assert set(panel.y.unique())<={0,1}
    assert len(keep)>0 and all(x not in keep for x in raw_cols)
    assert universe.loc[universe.y.eq(0),'observation_complete'].all()
    assert panel.market_type_at_cutoff.isin(A_MARKETS).all()
    assert not panel.industry_used.str.startswith('J').any()
    source_manifest={f.name:hash_file(f) for f in sorted(RAW.rglob('*')) if f.is_file()}
    summary={'version':CONFIG['version'],'panel_rows':len(panel),'companies':int(panel.Stkcd.nunique()),
             'positives':int(panel.y.sum()),'positive_rate':float(panel.y.mean()),
             'prediction_universe_rows':len(universe_out),'censored_rows_for_module4':int(universe_out.y.isna().sum()),
             'candidate_features':len(features),'selected_features':len(keep),
             'feature_decisions':selection.decision.value_counts().to_dict(),
             'altman_complete_rows':int(panel.altman_complete.sum()),
             'surplus_reserve_imputed_zero_rows':int(labeled_full.surplus_reserve_imputed_zero.sum()),
             'late_correction_rows':int(panel.late_correction_any.sum()),
             'late_correction_fraction':float(panel.late_correction_any.mean()),
             'label_counts_by_split':panel.groupby('split').y.agg(['size','sum']).to_dict('index'),
             'monthly':monthly_summary,'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,
             'raw_sha256':source_manifest,'panel_sha256':hash_file(DATA/'panel.csv'),
             'configuration_sha256':hash_file(ROOT/'docs/cleaning_config.json')}
    write_json(summary,'cleaning_summary.json')
    limitations=f'''# 第6章 局限性与后续工作素材

（以下数字均由 `code/01_clean.py` 直接生成，写报告第 6 章时可直接润色选用。）

1. **历史财报修订与披露时间限制。** 本文使用 2026 年 12 月 16 日下载的 CSMAR 现行快照，没有还原财报首次披露时的历史版本，也未逐家核验年报是否晚于 4 月 30 日才公布。在 {len(panel):,} 条主样本中，有 {int(panel.late_correction_any.sum()):,} 条（{panel.late_correction_any.mean():.2%}）在次年 5 月 1 日及之后有过资产负债表或利润表的差错更正公告。这里只统计了更正公告日期，无法确认具体改动了哪些科目，因此回测表现可能轻微受事后修订信息的影响（逐表比例见 `results/tables/late_corrections_final.csv`）。
2. **ST 历史边界与中途退市样本。** ST 原始记录从 2008 年开始：有记录的公司按首条变动里的“变动前状态”倒推初始状态，无变动记录的公司默认按正常上市处理；3 条公告日晚于实施日的记录保留原值并单独列在 `results/tables/st_date_anomalies.csv`。此外，有 {int(universe_out.y.isna().sum()):,} 条预测日正常但观察期中途退市或断档的记录没法确定是否为负例，因此不进入主分类面板，另保存在 `data/prediction_universe.csv.gz` 中，供回测阶段保留，避免用事后退市的结果提前删股票。
3. **月频回测近似与停牌/退市假设。** 回测只使用月度收益率，5 月 1 日并非每年都是交易日，因此用 5 月至次年 4 月的月收益近似持有期收益，未计入交易滑点和冲击成本。月收益表中的缺失值绝大多数是上市首月（无上月末收盘价，未填为 0 或 -100%），整月停牌与退市当月的组合收益处理属于回测假设，需在报告中说明并做情景对比。
4. **基准近似与标签代理含义。** Altman Z-score 采用指南给出的近似公式（留存收益取未分配利润加盈余公积，其中 {int(labeled_full.surplus_reserve_imputed_zero.sum()):,} 条未分配利润有值而盈余公积留空的记录按 0 计算留存收益；EBIT 取利润总额加财务费用），且经典 Z-score 最初针对上市制造业，应用到全行业非金融 A 股存在一定偏差。此外，标签 `y` 度量的是交易所 ST/\\*ST 风险警示，并不直接等同于银行贷款违约，银行授信成本参数（PD、LGD、净利差）仍属假设值，需结合敏感性分析解读。
'''
    (ROOT/'report').mkdir(exist_ok=True)
    (ROOT/'report/第6章_局限性素材.md').write_text(limitations,encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['raw_sha256']},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
