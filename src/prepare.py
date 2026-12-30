"""Verify genuine ULB source; deduplicate exact rows and split by elapsed time."""
from pathlib import Path
from zipfile import ZipFile
import hashlib,json,gzip
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'; PROCESSED=DATA/'processed'; REPORTS=ROOT/'reports'; MODELS=ROOT/'models'
SOURCE=DATA/'original/creditcardfraud.zip'
SOURCE_SHA='a0360ce715992212e9ac72d8ccdca97f4be87dc1fdf2bed011358f7ab409a28a'
CSV_SHA='76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'
COLS=['Time']+[f'V{i}' for i in range(1,29)]+['Amount','Class']; FEATURES=COLS[1:-1]; TARGET='Class'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def config():return json.loads((ROOT/'analysis_config.json').read_text())
def dump(path,d):path.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.item())+'\n',encoding='utf-8')
def save(d,name,where=REPORTS):d.to_csv(where/name,index=False,float_format='%.15g');return d
def raw_data():
    assert sha(SOURCE)==SOURCE_SHA,'Source archive checksum mismatch'
    with ZipFile(SOURCE) as z:
        assert z.namelist()==['creditcard.csv']
        with z.open('creditcard.csv') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==CSV_SHA
        with z.open('creditcard.csv') as f:d=pd.read_csv(f,float_precision='round_trip')
    assert d.shape==(284807,31) and list(d.columns)==COLS
    assert not d.isna().any().any() and np.isfinite(d).all().all()
    assert set(d.Class.unique())=={0,1} and d.Time.is_monotonic_increasing and (d.Amount>=0).all()
    return d
def materialize_csv(clean):
    """Losslessly copy retained numeric source CSV lines and append split + source row number."""
    keep=dict(zip(clean.source_row_number,clean.split))
    with ZipFile(SOURCE) as z, z.open('creditcard.csv') as inp, open(PROCESSED/'creditcard_clean.csv.gz','wb') as rawout:
        with gzip.GzipFile(filename='',mode='wb',fileobj=rawout,compresslevel=5,mtime=0) as out:
            hdr=inp.readline().rstrip(b'\r\n')
            out.write(b'source_row_number,'+hdr+b',split\n')
            count=0
            for idx,line in enumerate(inp,1):
                split=keep.get(idx)
                if split is not None:
                    out.write(str(idx).encode()+b','+line.rstrip(b'\r\n')+b','+split.encode()+b'\n');count+=1
            assert idx==284807 and count==len(clean)
def prepare(materialize=False):
    """Source + row manifest is lossless processed-data representation. Optionally write full cleaned CSV."""
    for p in [PROCESSED,REPORTS,MODELS]:p.mkdir(parents=True,exist_ok=True)
    raw=raw_data(); duplicate=raw.duplicated(keep='first')
    clean=raw.loc[~duplicate].copy();clean.insert(0,'source_row_number',clean.index+1)
    assert not clean[COLS[:-1]].duplicated().any()
    cfg=config();a,b=clean.Time.quantile([cfg['train_fraction'],cfg['validation_end_fraction']])
    clean['split']=np.select([clean.Time.lt(a),clean.Time.lt(b)],['train','validation'],default='test')
    clean['hour']=(clean.Time//3600).astype(int)
    clean.reset_index(drop=True,inplace=True)
    # Manifest preserves exact retained source rows, labels and order without duplicating 29 anonymized features.
    keep=clean[['source_row_number','Time','Class','split']].copy()
    keep.to_csv(PROCESSED/'cleaned_transaction_index.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    raw_index=pd.DataFrame({'source_row_number':np.arange(1,len(raw)+1),'retained':~duplicate,'duplicate_removed':duplicate,'Class':raw.Class})
    raw_index.to_csv(PROCESSED/'original_row_audit.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    if materialize:
        materialize_csv(clean)
        print('Materialized full feature table:',PROCESSED/'creditcard_clean.csv.gz',flush=True)
    s=clean.groupby('split',sort=False).agg(n=('Class','size'),frauds=('Class','sum'),first_second=('Time','min'),last_second=('Time','max')).reset_index()
    s['legitimate']=s.n-s.frauds;s['fraud_rate']=s.frauds/s.n
    save(s,'split_summary.csv')
    counts=pd.DataFrame([{'stage':'Source','rows':len(raw),'fraud':int(raw.Class.sum()),'legitimate':int((raw.Class==0).sum())},{'stage':'Exact repeated rows removed','rows':int(duplicate.sum()),'fraud':int(raw.loc[duplicate,'Class'].sum()),'legitimate':int((raw.loc[duplicate,'Class']==0).sum())},{'stage':'Cleaned','rows':len(clean),'fraud':int(clean.Class.sum()),'legitimate':int((clean.Class==0).sum())}])
    save(counts,'class_balance.csv')
    tr=clean[clean.split=='train']
    byhour=clean.groupby(['split','hour'],sort=False).agg(transactions=('Class','size'),frauds=('Class','sum')).reset_index();byhour['fraud_rate']=byhour.frauds/byhour.transactions
    save(byhour,'chronological_counts.csv')
    rows=[]
    for label,g in tr.groupby('Class'):
        for f in ['Amount']+FEATURES[:-1]:
            v=g[f];rows.append({'class':label,'feature':f,'n':len(v),'mean':v.mean(),'sd':v.std(),'min':v.min(),'p25':v.quantile(.25),'median':v.median(),'p75':v.quantile(.75),'max':v.max()})
    save(pd.DataFrame(rows),'training_descriptive_statistics.csv')
    corr=tr[FEATURES+[TARGET]].corr();corr.to_csv(REPORTS/'training_correlation.csv',float_format='%.12g')
    save(pd.DataFrame({'column':COLS,'dtype':raw.dtypes.astype(str).values,'missing':raw.isna().sum().values,'unique':raw.nunique().values,'predictor':[c in FEATURES for c in COLS]}),'column_audit.csv')
    q={'source_shape':list(raw.shape),'source_frauds':int(raw.Class.sum()),'source_fraud_rate':float(raw.Class.mean()),'missing_cells':0,'exact_repeats_removed':int(duplicate.sum()),'fraud_repeats_removed':int(raw.loc[duplicate,'Class'].sum()),'clean_rows':len(clean),'clean_frauds':int(clean.Class.sum()),'clean_legitimate':int((clean.Class==0).sum()),'clean_fraud_rate':float(clean.Class.mean()),'train_end_exclusive':float(a),'validation_end_exclusive':float(b),'source_sha256':SOURCE_SHA,'csv_sha256':CSV_SHA,'features':FEATURES,'note':'Treat exact source repeats as duplicates, not proven same transaction; time ties stay within one split. No customer/card ID, label-availability timestamps, or verified raw PCA fit procedure.'}
    dump(REPORTS/'data_quality.json',q)
    return clean,q
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--materialize',action='store_true');a=p.parse_args()
    _,q=prepare(a.materialize);print(json.dumps(q,indent=2))
