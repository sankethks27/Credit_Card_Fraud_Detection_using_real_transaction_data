"""Validate source integrity, exact clean features, chronological splits, metrics and outputs."""
import base64,json,unittest
from zipfile import ZipFile
import numpy as np,pandas as pd
from src.prepare import ROOT,DATA,PROCESSED,REPORTS,MODELS,SOURCE,SOURCE_SHA,CSV_SHA,COLS,FEATURES,raw_data,sha,config
from src.model import metrics,threshold_search,undersample
from src.predict import load_saved,replay_test
def report(n):return pd.read_csv(REPORTS/n)
class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=raw_data()
        cls.clean=pd.read_csv(PROCESSED/'creditcard_clean.csv.gz',float_precision='round_trip')
        cls.index=pd.read_csv(PROCESSED/'cleaned_transaction_index.csv.gz')
        cls.meta=json.loads((MODELS/'model_metadata.json').read_text())
        cls.cfg=config()
    def test_01_source_archive(self):
        self.assertEqual(sha(SOURCE),SOURCE_SHA);self.assertEqual(self.raw.shape,(284807,31))
        self.assertEqual(self.raw.Class.sum(),492);self.assertEqual(self.raw.isna().sum().sum(),0)
        self.assertEqual(self.raw.duplicated().sum(),1081)
        with ZipFile(SOURCE) as z:self.assertEqual(z.testzip(),None)
    def test_02_full_cleaned_feature_table_lossless(self):
        d=self.clean;self.assertEqual(len(d),283726);self.assertEqual(d.Class.sum(),473)
        self.assertEqual(list(d.columns),['source_row_number']+COLS+['split'])
        self.assertTrue(d.source_row_number.is_unique);self.assertFalse(d[COLS].duplicated().any())
        np.testing.assert_array_equal(d.source_row_number,self.index.source_row_number)
        pd.testing.assert_frame_equal(d[COLS].reset_index(drop=True),self.raw.iloc[d.source_row_number.to_numpy()-1][COLS].reset_index(drop=True),check_exact=True)
    def test_03_row_audit(self):
        audit=pd.read_csv(PROCESSED/'original_row_audit.csv.gz')
        self.assertEqual(len(audit),284807);self.assertEqual(audit.duplicate_removed.sum(),1081)
        self.assertEqual(audit.loc[audit.duplicate_removed,'Class'].sum(),19)
        np.testing.assert_array_equal(audit.loc[audit.retained,'source_row_number'],self.index.source_row_number)
    def test_04_chronology(self):
        d=self.clean
        self.assertEqual(d.groupby('split').size().to_dict(),{'test':56746,'train':170235,'validation':56745})
        self.assertEqual(d.groupby('split').Class.sum().to_dict(),{'test':74,'train':342,'validation':57})
        self.assertLess(d[d.split.eq('train')].Time.max(),d[d.split.eq('validation')].Time.min())
        self.assertLess(d[d.split.eq('validation')].Time.max(),d[d.split.eq('test')].Time.min())
        self.assertEqual(d.groupby('Time').split.nunique().max(),1)
    def test_05_resampling_train_only(self):
        t=self.clean[self.clean.split.eq('train')]
        u=undersample(t,self.cfg);manifest=report('undersampled_training_index.csv')
        self.assertEqual(len(u),7182);self.assertEqual(u.Class.sum(),342)
        self.assertEqual((u.Class==0).sum(),6840)
        np.testing.assert_array_equal(u.source_row_number,manifest.source_row_number)
        self.assertEqual(set(u[u.Class.eq(1)].source_row_number),set(t[t.Class.eq(1)].source_row_number))
    def test_06_features_and_artifact(self):
        self.assertEqual(len(FEATURES),29);self.assertEqual(FEATURES,[f'V{i}' for i in range(1,29)]+['Amount'])
        self.assertEqual(self.meta['features'],FEATURES)
        for b in (False,True):
            m,_=load_saved(b);self.assertEqual(list(m.feature_names_in_),FEATURES)
    def test_07_validation_model_selection(self):
        d=report('validation_model_comparison.csv')
        self.assertEqual(len(d),8);self.assertEqual(d.selected.sum(),1)
        c=d[d.selected].iloc[0];self.assertEqual(c.model,self.meta['selected_model'])
        self.assertAlmostEqual(c.average_precision,d[~d.model.str.contains('baseline')].average_precision.max())
        self.assertAlmostEqual(c.average_precision,self.meta['selected_validation_ap'],places=12)
    def test_08_cutoff_recomputed(self):
        v=self.clean[self.clean.split.eq('validation')]
        m,_=load_saved();s=m.predict_proba(v[FEATURES])[:,1];cut,sweep=threshold_search(v.Class,s)
        self.assertAlmostEqual(cut,self.meta['threshold'],places=12)
        self.assertEqual(sweep.chosen.sum(),1)
        self.assertAlmostEqual(sweep.loc[sweep.chosen,'f2'].iloc[0],sweep.f2.max())
        self.assertAlmostEqual(cut,sweep.loc[sweep.f2.eq(sweep.f2.max()),'threshold'].max())
    def test_09_test_replay_and_metrics(self):
        d=self.clean[self.clean.split.eq('test')]
        self.assertEqual(replay_test(self.clean),56746)
        r=report('test_metrics.csv')
        for i,threshold in enumerate([self.meta['threshold'],.5,.5]):
            m,_=load_saved(i==2);s=m.predict_proba(d[FEATURES])[:,1];actual=metrics(d.Class,s,threshold)
            for k in ['precision','recall','f1','f2','accuracy','average_precision','roc_auc','brier','tn','fp','fn','tp']:
                self.assertAlmostEqual(actual[k],r.iloc[i][k],places=11)
        self.assertEqual(tuple(r.iloc[0][['tn','fp','fn','tp']]),(56660,12,20,54))
        self.assertEqual(tuple(r.iloc[2][['tn','fp','fn','tp']]),(56672,0,74,0))
    def test_10_bootstrap_intervals(self):
        b=report('test_bootstrap_draws.csv');ci=report('test_bootstrap_intervals.csv')
        self.assertEqual(len(b),300)
        for r in ci.itertuples():
            self.assertEqual(r.valid_reps,300);self.assertAlmostEqual(r.lower_95,b[r.metric].quantile(.025),places=11)
            self.assertAlmostEqual(r.upper_95,b[r.metric].quantile(.975),places=11)
    def test_11_workload_and_calibration(self):
        r=report('test_metrics.csv');w=report('test_alert_workload.csv')
        np.testing.assert_array_equal(w.alerts,r.alerts);np.testing.assert_array_equal(w.fraud_alerts,r.tp)
        np.testing.assert_array_equal(w.legitimate_alerts,r.fp);np.testing.assert_array_equal(w.missed_frauds,r.fn)
        c=report('test_calibration.csv')
        for _,g in c.groupby('model'):
            self.assertEqual(g.n.sum(),56746);self.assertEqual(g.frauds.sum(),74)
    def test_12_notebook_reconciliation(self):
        n=json.loads((ROOT/'notebooks/Credit_Card_Fraud_Detection.ipynb').read_text())
        cells=[c for c in n['cells'] if c['cell_type']=='code'];self.assertEqual(len(cells),10)
        self.assertEqual([c['execution_count'] for c in cells],list(range(1,11)))
        outs=[o for c in cells for o in c['outputs']]
        self.assertFalse(any(o['output_type']=='error' for o in outs))
        self.assertTrue(any('Notebook reconciliation checks: PASS' in ''.join(o.get('text',[])) for o in outs))
        imgs=[base64.b64decode(''.join(o['data']['image/png'])) for o in outs if 'image/png' in o.get('data',{})]
        figures=[p.read_bytes() for p in (REPORTS/'figures').glob('*.png')]
        self.assertEqual(len(imgs),12);self.assertEqual(set(imgs),set(figures))
        self.assertGreater((REPORTS/'Credit_Card_Fraud_Detection.html').stat().st_size,500000)
if __name__=='__main__':unittest.main()
