"""Offline reproduction of held-out benchmark scores. No production scoring service."""
import json
import joblib,sklearn,numpy as np,pandas as pd
from .prepare import ROOT,DATA,MODELS,PROCESSED,REPORTS,FEATURES,sha,raw_data
def load_saved(baseline=False):
    meta=json.loads((MODELS/'model_metadata.json').read_text())
    if meta['sklearn_version']!=sklearn.__version__:raise ValueError('Use matching pinned scikit-learn version.')
    key='baseline' if baseline else 'model';p=MODELS/meta[key+'_file']
    if sha(p)!=meta[key+'_sha256']:raise ValueError('Checksum mismatch; never load untrusted joblib files.')
    return joblib.load(p),meta
def replay_test(clean=None):
    if clean is None:
        idx=pd.read_csv(PROCESSED/'cleaned_transaction_index.csv.gz')
        rows=idx[idx.split.eq('test')];raw=raw_data();t=raw.iloc[rows.source_row_number.to_numpy()-1]
    else:t=clean[clean.split.eq('test')]
    m,meta=load_saved();base,_=load_saved(True)
    expected=pd.read_csv(REPORTS/'test_predictions.csv.gz',float_precision='round_trip')
    np.testing.assert_array_equal(t.Class,expected.actual)
    score=m.predict_proba(t[FEATURES])[:,1];b=base.predict_proba(t[FEATURES])[:,1]
    np.testing.assert_allclose(score,expected.selected_score,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(b,expected.baseline_score,rtol=1e-10,atol=1e-12)
    np.testing.assert_array_equal(score>=meta['threshold'],expected.selected_cutoff_class)
    return len(t)
if __name__=='__main__':print('Replayed held-out rows:',replay_test())
