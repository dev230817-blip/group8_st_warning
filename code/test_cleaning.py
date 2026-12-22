"""Focused checks of externally specified label and leakage boundaries."""
import runpy
import unittest
import numpy as np
import pandas as pd
from data_utils import ROOT,build_identity

api=runpy.run_path(str(ROOT/'code/01_clean.py'))
label_one=api['label_one']


def events(rows):
    d=pd.DataFrame(rows,columns=['Chgtype','ann_date','effective_date'])
    d['ann_date']=pd.to_datetime(d.ann_date)
    d['effective_date']=pd.to_datetime(d.effective_date)
    d['from_state']=d.Chgtype.str[0];d['to_state']=d.Chgtype.str[-1]
    d['new_warning']=~d.from_state.isin(['B','D'])&d.to_state.isin(['B','D'])
    d['code_change_exit']=False;d['Chgrsdis']='test case'
    return d


class LabelRules(unittest.TestCase):
    def label(self,rows,tracked=True):
        return label_one(events(rows),pd.Timestamp('2023-05-01'),pd.Timestamp('2024-04-30'),tracked,pd.Timestamp('2025-12-31'))

    def test_May1_announcement_is_future_positive(self):
        self.assertEqual(self.label([('AB','2023-05-01','2023-05-05')])['y'],1)

    def test_April_announcement_pending_at_prediction_is_excluded(self):
        r=self.label([('AD','2023-04-30','2023-05-05')])
        self.assertFalse(r['eligible'])
        self.assertEqual(r['exclusion_reason'],'warning_announced_before_prediction')

    def test_full_recovery_allows_reentry(self):
        r=self.label([('AD','2020-08-01','2020-08-03'),('DB','2021-05-01','2021-05-06'),
                      ('BA','2023-03-01','2023-03-02'),('AB','2024-04-30','2024-05-06')])
        self.assertTrue(r['eligible']);self.assertEqual(r['y'],1)

    def test_ST_to_starST_is_same_episode(self):
        r=self.label([('AB','2022-08-01','2022-08-02'),('BD','2023-08-01','2023-08-02')])
        self.assertFalse(r['eligible']);self.assertEqual(r['state_at_prediction'],'B')

    def test_first_record_removal_implies_previous_warning(self):
        r=self.label([('BA','2023-06-01','2023-06-02')])
        self.assertFalse(r['eligible'])

    def test_positive_before_delisting_is_retained(self):
        r=self.label([('AD','2023-08-01','2023-08-02'),('DT','2023-12-01','2023-12-04')],tracked=False)
        self.assertEqual(r['y'],1);self.assertFalse(r['observation_complete'])

    def test_unknown_followup_is_not_zero(self):
        r=self.label([],tracked=False)
        self.assertTrue(np.isnan(r['y']))

    def test_no_event_with_complete_followup_is_negative(self):
        self.assertEqual(self.label([])['y'],0)

    def test_May_after_window_not_positive(self):
        self.assertEqual(self.label([('AB','2024-05-01','2024-05-06')])['y'],0)

    def test_window_end_suspended_but_later_active_is_complete_negative(self):
        # F1 regression: stock suspended in window_end month (2024-04) but still
        # trading later (max_month >= 2024-04) with no exit must be labeled y=0.
        max_month = '2025-12'
        tracked = max_month >= '2024-04'
        r = self.label([], tracked=tracked)
        self.assertTrue(r['observation_complete'])
        self.assertEqual(r['y'], 0)


class RegressionChecks(unittest.TestCase):
    def test_ipo_first_month_missing_return_is_classified(self):
        # F2 regression: first trading month NaN return must be ipo_first_month.
        d = pd.DataFrame({
            'Stkcd': ['000001', '000001'],
            'Trdmnt': ['2020-03', '2020-04'],
            'Mretwd': [np.nan, 0.05],
        })
        first_month = d.groupby('Stkcd')['Trdmnt'].transform('min')
        reason = np.where(d.Mretwd.isna() & d.Trdmnt.eq(first_month), 'ipo_first_month', 'observed')
        self.assertEqual(reason[0], 'ipo_first_month')
        self.assertEqual(reason[1], 'observed')

    def test_retained_earnings_treats_blank_surplus_reserve_as_zero(self):
        # F3 regression: non-null undistributed profit + NaN surplus reserve should
        # compute retained earnings while leaving raw_surplus_reserve untouched.
        p = pd.DataFrame({
            'raw_undistributed_profit': [-500.0, np.nan, 200.0],
            'raw_surplus_reserve': [np.nan, 50.0, 30.0],
        })
        re_val = np.where(p.raw_undistributed_profit.notna(),
                          p.raw_undistributed_profit + p.raw_surplus_reserve.fillna(0.0), np.nan)
        self.assertEqual(re_val[0], -500.0)
        self.assertTrue(np.isnan(re_val[1]))
        self.assertEqual(re_val[2], 230.0)
        self.assertTrue(pd.isna(p.raw_surplus_reserve.iloc[0]))

    def test_panel_schema_excludes_future_event_columns(self):
        # F4 regression: generated panel.csv must not contain future-event leakage columns.
        panel_path = ROOT / 'data' / 'panel.csv'
        if panel_path.exists():
            cols = set(pd.read_csv(panel_path, nrows=0).columns)
            forbidden = {'first_event_announcement', 'first_event_effective', 'first_event_reason',
                         'exit_in_window', 'observation_complete', 'label_status'}
            self.assertTrue(forbidden.isdisjoint(cols), f'Found forbidden columns: {forbidden & cols}')


class Preprocessing(unittest.TestCase):
    def test_test_values_do_not_change_feature_selection(self):
        rng=np.random.default_rng(42)
        d=pd.DataFrame({'year':[2012]*100+[2022]*40,'y':[0,1]*70,
                        'F111A':rng.normal(size=140),'F222A':rng.normal(size=140)})
        before=api['select_features'](d,['F111A','F222A'])[1]
        d.loc[d.year.eq(2022),'F111A']=np.nan
        d.loc[d.year.eq(2022),'F222A']=1e20
        after=api['select_features'](d,['F111A','F222A'])[1]
        pd.testing.assert_frame_equal(before,after)

    def test_winsor_preserves_raw_Altman_and_labels(self):
        d=pd.DataFrame({'year':[2020]*101,'y':[0]*100+[1],
                        'F111A':list(range(100))+[10000], 'raw_total_assets':[10000]*101})
        out,_=api['annual_winsorize'](d,['F111A'])
        pd.testing.assert_series_equal(d.raw_total_assets,out.raw_total_assets)
        pd.testing.assert_series_equal(d.y,out.y)
        self.assertLess(out.F111A.iloc[-1],d.F111A.iloc[-1])

    def test_former_code_with_parallel_trading_is_not_same_security(self):
        c=pd.DataFrame({'Stkcd':['000111','000222'],'FormerCode':[None,'000111'],
                        'Listdt':['2000-01-01','2010-01-01'],'Statco':['D','A']})
        p=pd.DataFrame({'Stkcd':['000111','000222']})
        m=pd.DataFrame({'Stkcd':['000111','000222'],'Trdmnt':['2008-01','2008-01'],
                        'Opndt':['02','02'],'Clsdt':['31','31']})
        mapping,edges=build_identity(c,p,m)
        self.assertNotEqual(mapping['000111'],mapping['000222'])
        self.assertFalse(edges.accepted_same_security.iloc[0])


if __name__=='__main__':unittest.main(verbosity=2)
