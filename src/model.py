"""Compare imbalance methods on earlier records; select with validation, evaluate later test."""
import json,time
import numpy as np,pandas as pd,joblib,sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_recall_curve,roc_curve,confusion_matrix,brier_score_loss,log_loss)
from .prepare import ROOT,DATA,PROCESSED,REPORTS,MODELS,FEATURES,TARGET,prepare,save,dump,sha,config
BASE='Prior / majority baseline'
def linear(weight=None,seed=42):
    return Pipeline([('scale',StandardScaler()),('classifier',LogisticRegression(C=1,max_iter=400,class_weight=weight,random_state=seed))])
def specs(seed):
    return [
      (BASE,DummyClassifier(strategy='prior'),'all','None'),
      ('Logistic regression',linear(seed=seed),'all','None'),
      ('Balanced logistic regression',linear('balanced',seed),'all','Class weights'),
      ('Undersampled logistic regression',linear(seed=seed),'undersampled','Random majority undersampling'),
      ('Undersampled random forest',RandomForestClassifier(n_estimators=140,max_depth=12,min_samples_leaf=2,random_state=seed,n_jobs=1),'undersampled','Random majority undersampling'),
      ('Undersampled extra trees',ExtraTreesClassifier(n_estimators=140,max_depth=12,min_samples_leaf=2,random_state=seed,n_jobs=1),'undersampled','Random majority undersampling'),
      ('Histogram gradient boosting',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,min_samples_leaf=30,learning_rate=.1,early_stopping=False,random_state=seed),'all','None'),
      ('Balanced histogram gradient boosting',HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,min_samples_leaf=30,learning_rate=.1,class_weight='balanced',early_stopping=False,random_state=seed),'all','Class weights')
    ]
def undersample(train,cfg):
    p=train[train.Class.eq(1)];n=train[train.Class.eq(0)]
    n=n.sample(n=min(len(n),cfg['negative_to_positive_ratio']*len(p)),random_state=cfg['seed'])
    return pd.concat([p,n]).sort_index()
def metrics(y,s,t=.5):
    y=np.asarray(y,dtype=int);s=np.asarray(s,dtype=float);pred=s>=t
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    safe=lambda a,b:float(a/b) if b else 0.
    prec=safe(tp,tp+fp);rec=safe(tp,tp+fn);spec=safe(tn,tn+fp)
    return {'n':len(y),'frauds':int(y.sum()),'prevalence':float(y.mean()),'threshold':float(t),'accuracy':safe(tp+tn,len(y)),'balanced_accuracy':(rec+spec)/2,'precision':prec,'recall':rec,'specificity':spec,'f1':safe(2*prec*rec,prec+rec),'f2':safe(5*prec*rec,4*prec+rec),'average_precision':average_precision_score(y,s),'roc_auc':roc_auc_score(y,s),'brier':brier_score_loss(y,s),'log_loss':log_loss(y,np.clip(s,1e-15,1-1e-15),labels=[0,1]),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'alerts':int(pred.sum()),'alert_rate':float(pred.mean())}
def threshold_search(y,s):
    y=np.asarray(y,dtype=int);s=np.asarray(s,dtype=float)
    p,r,thr=precision_recall_curve(y,s)
    p,r=p[:-1],r[:-1]
    p=np.r_[p,0.];r=np.r_[r,0.];thr=np.r_[thr,np.nextafter(1.,np.inf)]
    f2=np.divide(5*p*r,4*p+r,out=np.zeros_like(p),where=4*p+r>0)
    f1=np.divide(2*p*r,p+r,out=np.zeros_like(p),where=p+r>0)
    tp=np.rint(r*y.sum()).astype(int);alert=np.searchsorted(np.sort(s),thr,side='left');alert=len(y)-alert
    sweep=pd.DataFrame({'threshold':thr,'precision':p,'recall':r,'f1':f1,'f2':f2,'alerts':alert,'tp':tp,'fp':alert-tp})
    best=sweep.sort_values(['f2','threshold'],ascending=False).iloc[0]
    sweep['chosen']=sweep.threshold.eq(best.threshold)
    return float(best.threshold),sweep
def curves(y,s,label):
    p,r,th=precision_recall_curve(y,s);f,t,th2=roc_curve(y,s)
    return pd.DataFrame({'model':label,'precision':p,'recall':r,'threshold':np.r_[th,np.nan]}),pd.DataFrame({'model':label,'fpr':f,'tpr':t,'threshold':th2})
def calibration(y,s,label):
    # Fixed 10 equal-width score intervals, empty bins omitted; scores are not validated probabilities.
    d=pd.DataFrame({'actual':np.asarray(y,int),'score':s})
    d['bin']=pd.cut(d.score,np.linspace(0,1,11),include_lowest=True)
    g=d.groupby('bin',observed=True).agg(n=('actual','size'),frauds=('actual','sum'),mean_score=('score','mean'),observed_fraud_rate=('actual','mean')).reset_index()
    g['bin']=g['bin'].astype(str);g['model']=label
    return g
def bootstrap(y,s,t,cfg):
    rng=np.random.default_rng(cfg['seed']+10);y=np.asarray(y,int);s=np.asarray(s,float)
    keys=['average_precision','roc_auc','precision','recall','f1','f2','balanced_accuracy','brier']
    records=[]
    # Row bootstrap is conditional on fixed model, assumes exchangeable rows (card ID unavailable).
    for i in range(cfg['bootstrap_reps']):
        idx=rng.integers(0,len(y),len(y));yy=y[idx];ss=s[idx]
        if np.unique(yy).size<2:continue
        m=metrics(yy,ss,t);records.append({'draw':i+1,**{k:m[k] for k in keys}})
    d=pd.DataFrame(records);obs=metrics(y,s,t)
    ci=pd.DataFrame([{'metric':k,'observed':obs[k],'lower_95':d[k].quantile(.025),'upper_95':d[k].quantile(.975),'valid_reps':len(d),'requested_reps':cfg['bootstrap_reps'],'method':'Conditional row-bootstrap percentile; transaction independence unverified'} for k in keys])
    return d,ci
def train(clean=None):
    cfg=config()
    if clean is None:clean,_=prepare()
    tr=clean[clean.split.eq('train')];v=clean[clean.split.eq('validation')];te=clean[clean.split.eq('test')]
    sample=undersample(tr,cfg);ds={'all':tr,'undersampled':sample}
    save(sample[['source_row_number',TARGET]],'undersampled_training_index.csv')
    save(pd.DataFrame([{'training_design':k,'rows':len(d),'fraud':int(d.Class.sum()),'legitimate':int((d.Class==0).sum()),'fraud_rate':d.Class.mean()} for k,d in ds.items()]),'training_resampling.csv')
    rows=[];models={};scores={};val_pred=[]
    for label,m,method,imb in specs(cfg['seed']):
        d=ds[method];start=time.monotonic()
        m.fit(d[FEATURES],d.Class);s=m.predict_proba(v[FEATURES])[:,1];runtime=time.monotonic()-start
        met=metrics(v.Class,s);rows.append({'model':label,'imbalance_method':imb,'training_rows':len(d),'train_frauds':int(d.Class.sum()),'training_seconds':runtime,**met})
        models[label]=m;scores[label]=s
        val_pred.append(pd.DataFrame({'model':label,'record_index':np.arange(1,len(v)+1),'actual':v.Class.to_numpy(),'score':s}))
        print(label,'validation AP',round(met['average_precision'],6),'seconds',round(runtime,1),flush=True)
    board=pd.DataFrame(rows).sort_values(['average_precision','model'],ascending=[False,True]).reset_index(drop=True)
    winner=board[board.model.ne(BASE)].iloc[0].model;board['selected']=board.model.eq(winner);save(board,'validation_model_comparison.csv')
    pd.concat(val_pred,ignore_index=True).to_csv(REPORTS/'validation_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.17g')
    m=models[winner];base=models[BASE];vs=scores[winner];cut,sweep=threshold_search(v.Class,vs)
    save(sweep,'validation_threshold_sweep.csv')
    save(pd.DataFrame([{'evaluation':'validation_selected_cutoff',**metrics(v.Class,vs,cut)},{'evaluation':'validation_default_cutoff',**metrics(v.Class,vs,.5)}]),'validation_cutoff_metrics.csv')
    # The only use of test scores occurs after model and cutoff frozen.
    test_y=te.Class.to_numpy();s=m.predict_proba(te[FEATURES])[:,1];b=base.predict_proba(te[FEATURES])[:,1]
    rows=[]
    for eval_,label,score,t in [('selected_validation_cutoff',winner,s,cut),('selected_default_cutoff',winner,s,.5),('majority_baseline',BASE,b,.5)]:
        rows.append({'evaluation':eval_,'model':label,**metrics(test_y,score,t)})
    tm=save(pd.DataFrame(rows),'test_metrics.csv')
    pd.DataFrame({'test_record_index':np.arange(1,len(te)+1),'actual':test_y,'selected_score':s,'selected_cutoff_class':(s>=cut).astype(int),'default_cutoff_class':(s>=.5).astype(int),'baseline_score':b}).to_csv(REPORTS/'test_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.17g')
    pr=[];roc=[];cal=[]
    for label,score in [(winner,s),(BASE,b)]:
        p,r=curves(test_y,score,label);pr.append(p);roc.append(r);cal.append(calibration(test_y,score,label))
    save(pd.concat(pr,ignore_index=True),'test_pr_curve.csv');save(pd.concat(roc,ignore_index=True),'test_roc_curve.csv');save(pd.concat(cal,ignore_index=True),'test_calibration.csv')
    draw,ci=bootstrap(test_y,s,cut,cfg);save(draw,'test_bootstrap_draws.csv');save(ci,'test_bootstrap_intervals.csv')
    # Aggregate error/alert workload, no victim or merchant identifying data.
    workload=[]
    for label,score,t in [('Validation-selected cutoff',s,cut),('Default cutoff',s,.5),('Majority baseline',b,.5)]:
        a=score>=t;amount=te.Amount.to_numpy()
        workload.append({'evaluation':label,'alerts':int(a.sum()),'fraud_alerts':int((a&(test_y==1)).sum()),'legitimate_alerts':int((a&(test_y==0)).sum()),'missed_frauds':int((~a&(test_y==1)).sum()),'amount_of_alerted_frauds':float(amount[a&(test_y==1)].sum()),'amount_of_missed_frauds':float(amount[~a&(test_y==1)].sum()),'amount_of_legitimate_alerts':float(amount[a&(test_y==0)].sum())})
    save(pd.DataFrame(workload),'test_alert_workload.csv')
    # Aggregate time blocks, not case-level advice.
    d=pd.DataFrame({'hour':te.hour.to_numpy(),'actual':test_y,'alert':s>=cut})
    d['tp']=d.actual.eq(1)&d.alert;d['fp']=d.actual.eq(0)&d.alert
    g=d.groupby('hour').agg(n=('actual','size'),fraud=('actual','sum'),alerts=('alert','sum'),tp=('tp','sum'),fp=('fp','sum')).reset_index()
    g['fraud_rate']=g.fraud/g.n;g['recall']=g.tp/g.fraud.replace(0,np.nan);save(g,'test_hourly_workload.csv')
    mp=MODELS/'selected_fraud_classifier.joblib';bp=MODELS/'prior_baseline.joblib'
    joblib.dump(m,mp,compress=3);joblib.dump(base,bp,compress=3)
    meta={'selected_model':winner,'selected_validation_ap':float(board[board.selected].average_precision.iloc[0]),'threshold':cut,'default_threshold':.5,'features':FEATURES,'target':TARGET,'model_file':mp.name,'model_sha256':sha(mp),'baseline_file':bp.name,'baseline_sha256':sha(bp),'sklearn_version':sklearn.__version__,'numpy_version':np.__version__,'source_archive_sha256':sha(DATA/'original/creditcardfraud.zip'),'selection':'Highest validation AP among predefined non-baseline models; same validation selects maximum F2 threshold, higher threshold breaks ties; no refit after validation.','usage':cfg['usage']}
    dump(MODELS/'model_metadata.json',meta)
    summary={'selected_model':winner,'threshold':cut,'validation_model_comparison':board.to_dict('records'),'test_metrics':tm.to_dict('records'),'bootstrap':ci.to_dict('records'),'config':cfg,'note':'Historical two-day evaluation only. Anonymized components unknown; no card IDs, label delays, or independent future dataset. Resampling and class weighting can distort scores. F2 trades precision for recall; not a business-cost optimum.'}
    dump(REPORTS/'model_summary.json',summary)
    print(tm[['evaluation','model','average_precision','roc_auc','precision','recall','f1','f2','tn','fp','fn','tp']].to_string(index=False),flush=True)
    return summary
if __name__=='__main__':train()
