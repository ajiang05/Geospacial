import unittest
import numpy as np
import pandas as pd
from basis_analysis import prepare_basis, fit_relationships


class BasisTests(unittest.TestCase):
    def fixture(self, n=650):
        rng = np.random.default_rng(43)
        dates = pd.date_range('2012-01-06', periods=n, freq='W-FRI')
        shock = rng.normal(0, 4, n)
        freight = 25 + np.cumsum(shock) * .1
        # Deliberately inject a known two-week effect for pipeline verification only.
        change = -.015 * np.roll(np.diff(freight, prepend=freight[0]), 2) + rng.normal(0,.002,n)
        level = -.3 + np.cumsum(change)
        raw = pd.DataFrame({'date':dates,'market_name':'Illinois','market_type':'Elevator Bid',
                            'commodity':'Corn','bid':5+level,'futures_price':5.,
                            'basis':level,'contract_month':'Dec'})
        f = pd.DataFrame({'date':dates-pd.Timedelta(days=3),'location':'Lower Illinois',
                           'rate':freight*100/4.64})
        return raw, f

    def test_basis_identity_roll_and_missing_week(self):
        raw, freight = self.fixture(200)
        raw.loc[20,'basis'] += .1  # Must be rejected, not silently accepted.
        raw.loc[40:,'contract_month'] = 'Mar'
        raw = raw.drop(index=60)
        series,audit,_ = prepare_basis(raw,freight,'2012-01-01','2016-01-01')
        s = series['Illinois_Corn']
        self.assertAlmostEqual(s.basis.iloc[0], raw.bid.iloc[0]-5)
        self.assertTrue(pd.isna(s.basis.iloc[20]))
        self.assertTrue(pd.isna(s.basis_change.iloc[40]))
        self.assertTrue(s.basis_change.iloc[60:62].isna().all())
        self.assertEqual(audit.identity_mismatches.iloc[0],1)

    def test_contract_label_validation(self):
        raw, freight=self.fixture(150)
        raw['commodity']='Soybeans'
        _,audit,_=prepare_basis(raw,freight,'2012-01-01','2015-01-01')
        self.assertEqual(audit.invalid_contract_months.iloc[0],150)
        self.assertEqual(audit.usable_level_weeks.iloc[0],0)

    def test_lagged_holdout_pipeline(self):
        raw,freight=self.fixture()
        series,_,_=prepare_basis(raw,freight,'2012-01-01','2024-07-01')
        models,forecasts=fit_relationships(series)
        row=models.loc[models.test.eq('holdout') & models.lead_weeks.eq(2)].iloc[0]
        self.assertLess(row.beta,0)
        self.assertGreater(row.incremental_test_r2,.5)
        self.assertGreater(len(forecasts),26)
        self.assertTrue(models.q_bh_all_tests.between(0,1).all())

    def test_duplicate_observations_rejected(self):
        raw,freight=self.fixture(150)
        with self.assertRaisesRegex(ValueError,'Duplicate basis'):
            prepare_basis(pd.concat([raw,raw.iloc[:1]]),freight,'2012-01-01','2015-01-01')


if __name__=='__main__':
    unittest.main()
