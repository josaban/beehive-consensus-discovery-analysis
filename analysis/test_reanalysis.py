"""Isolation, causality and statistics checks. Run before the full experiment."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from features import Data, DEGENERATE
from selection import Config, Experiment, screen_pair, bh, aggregate
from evaluation import evaluate_outer, metrics, run

def fixture():
    rng=np.random.default_rng(42); frames=[]
    for h in [1,3,4,5]:
        n=36; y=np.tile([0,1],n//2)
        frames.append(pd.DataFrame(dict(hive_number=h,queen_presence=y,
            dt=pd.date_range('2022-06-01',periods=n,freq='h'),hour=np.arange(n)%24,
            orig_file=[f'{h}_{j}' for j in range(n)],pcen_0_mean=y*5+rng.normal(0,.1,n),
            pcen_1_mean=rng.normal(size=n),logmel_5_mean=rng.normal(0,1e-7,n),
            logmel_5_mean_RSI=rng.normal(size=n))))
    return Data(pd.concat(frames,ignore_index=True),
                ['pcen_0_mean','pcen_1_mean','logmel_5_mean','logmel_5_mean_RSI'])

class ReanalysisTests(unittest.TestCase):
    def test_structural_exclusion(self):
        d=fixture()
        self.assertEqual(len(d.excluded),2)
        for name in ['mfcc_0_std_MACD','logmel_5_cv_RSI_deseas_lag_24h','logmel_5_mean']:
            self.assertTrue(DEGENERATE.match(name))
        self.assertFalse(DEGENERATE.match('logmel_5_median'))
        self.assertFalse(DEGENERATE.match('delta_5_mean'))

    def test_validation_labels_and_values_do_not_change_training(self):
        d=fixture(); altered=d.frame.copy(); outside=~altered.hive_number.isin([1,3])
        altered.loc[outside,'queen_presence']=1-altered.loc[outside,'queen_presence']
        altered.loc[outside,'pcen_0_mean']+=1e6
        other=Data(altered,d.original_parents)
        self.assertEqual(d.eligible_parents([1,3]),other.eligible_parents([1,3]))
        x=d.generate(d.parents,[1,3]); z=other.generate(other.parents,[1,3]); tr=d.fit_mask([1,3])
        pd.testing.assert_frame_equal(x.loc[tr],z.loc[tr])
        pd.testing.assert_frame_equal(screen_pair(x,d.groups,d.y,(1,3)),screen_pair(z,other.groups,other.y,(1,3)))

    def test_future_and_current_not_in_past_rolling(self):
        d=fixture(); changed=d.frame.copy(); ix=np.flatnonzero(d.groups==5); t=ix[12]
        changed.loc[ix[12:],'pcen_0_mean']+=1000
        other=Data(changed,d.original_parents)
        name='pcen_0_mean_deseas_rolling_mean_6h'
        x=d.generate(['pcen_0_mean'],[1,3]); y=other.generate(['pcen_0_mean'],[1,3])
        np.testing.assert_array_equal(x.loc[ix[:13],name],y.loc[ix[:13],name])
        self.assertTrue(np.isnan(x.loc[ix[0],name]))

    def test_elapsed_time_gap(self):
        d=fixture(); f=d.frame.copy(); ix=np.flatnonzero(d.groups==5)
        f.loc[ix[12:],'dt']+=pd.Timedelta('3d'); f['hour']=pd.to_datetime(f.dt).dt.hour
        d=Data(f,d.original_parents); x=d.generate(['pcen_0_mean'],[1,3],hourly=False)
        self.assertTrue(np.isnan(x.loc[ix[12],'pcen_0_mean_rolling_mean_6h']))
        self.assertTrue(np.isnan(x.loc[ix[0],'pcen_0_mean_rel_change_6h']))

    def test_bh_and_scalar_mw(self):
        np.testing.assert_allclose(bh([.01,.04,.03,np.nan]),[.03,.04,.04,np.nan],equal_nan=True)
        d=fixture(); x=d.generate(['pcen_0_mean'],[1,3],temporal=False)
        r=screen_pair(x,d.groups,d.y,(1,3)); tr=d.fit_mask([1,3]); v=x.loc[tr,'pcen_0_mean'].to_numpy(); y=d.y[tr]
        scalar=mannwhitneyu(v[y==1],v[y==0],alternative='two-sided',method='auto')
        self.assertAlmostEqual(r.iloc[0].p,scalar.pvalue)
        a,_=aggregate(r,1,Config()); self.assertTrue(a.set_index('feature').loc['pcen_0_mean','strict_pass'])

    def test_confusion_convention(self):
        m=metrics([0,0,1,1],[.1,.7,.2,.9])
        self.assertEqual([m[c] for c in ['absent_TP','absent_FN','absent_FP','absent_TN']],[1,1,1,1])
        self.assertEqual(m['macro_f1'],.5)
        self.assertIsNone(metrics([0,1],[.9,.9])['absent_precision'])

    def test_complete_nested_run_and_outer_label_invariance(self):
        d=fixture(); cfg=Config(temporal=False,block_parents=1,k=2)
        with tempfile.TemporaryDirectory() as tmp:
            e=Experiment(d,Path(tmp)/'first',cfg)
            summary=run(e)
            self.assertTrue(summary['branches']['nested_selector']['complete'])
            _,p=evaluate_outer(e,5)
            f=d.frame.copy(); f.loc[f.hive_number==5,'queen_presence']=1-f.loc[f.hive_number==5,'queen_presence']
            e2=Experiment(Data(f,d.original_parents),Path(tmp)/'altered',cfg)
            _,q=evaluate_outer(e2,5)
            np.testing.assert_array_equal(p.prob_present,q.prob_present)
            self.assertEqual(p.threshold.tolist(),q.threshold.tolist())
            self.assertEqual(e.select([1,3,4])[0],e2.select([1,3,4])[0])
            # Resume unchanged works; a changed protocol cannot reuse the same cache.
            Experiment(d,Path(tmp)/'first',cfg)
            with self.assertRaises(ValueError): Experiment(d,Path(tmp)/'first',replace(cfg,k=1))

    def test_empty_selection_not_zero_score(self):
        d=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            e=Experiment(d,tmp,Config(class_delta=1.1,temporal=False))
            result=run(e)
            self.assertIsNone(result['branches']['nested_selector']['macro_f1'])
            self.assertIsNone(result['descriptive_gap'])

if __name__=='__main__': unittest.main(verbosity=2)
