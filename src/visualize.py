"""Build report charts from saved aggregate artifacts."""
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,FuncFormatter
from .prepare import REPORTS
TEAL='#008982';NAVY='#17354A';BLUE='#4779A6';GRAY='#8999A7';ORANGE='#D56745';BG='#F2F6F8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.titleweight':'bold','axes.labelcolor':NAVY,'text.color':NAVY,'axes.edgecolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,'axes.axisbelow':True,'legend.frameon':False})
def read(x):return pd.read_csv(REPORTS/x)
def save(fig,name):
    fig.savefig(REPORTS/'figures'/name,dpi=155,bbox_inches='tight',facecolor=fig.get_facecolor());plt.close(fig)
def pct(ax,axis='y'):getattr(ax,f'{axis}axis').set_major_formatter(PercentFormatter(1))
def confusion(ax,r,title):
    mat=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int)
    # Log color scale so rare fraud counts remain visible.
    ax.imshow(np.log1p(mat),cmap='Blues',vmin=0,vmax=np.log1p(mat.max()))
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f'{mat[i,j]:,}',ha='center',va='center',weight='bold',fontsize=16,color='white' if np.log1p(mat[i,j])>.58*np.log1p(mat.max()) else NAVY)
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Genuine','Fraud'],yticklabels=['Genuine','Fraud'],xlabel='Predicted class',ylabel='Actual class',title=title);ax.grid(False)
def prplot(ax,pr,r,winner,base):
    q=pr[pr.model.eq(winner)];ax.step(q.recall,q.precision,where='post',color=TEAL,lw=2,label=f'{winner} AP {r.average_precision:.3f}')
    ax.axhline(base.average_precision,color=GRAY,ls='--',label=f'Prior AP {base.average_precision:.4f}')
    ax.scatter(r.recall,r.precision,color=ORANGE,zorder=5,label='Validation-selected cutoff')
    ax.set(xlim=(0,1),ylim=(0,1.025),xlabel='Recall',ylabel='Precision');ax.legend(loc='lower left',fontsize=9)
def main():
    (REPORTS/'figures').mkdir(exist_ok=True)
    quality=json.loads((REPORTS/'data_quality.json').read_text());balance=read('class_balance.csv');spl=read('split_summary.csv')
    hour=read('chronological_counts.csv');samp=read('training_resampling.csv');cv=read('validation_model_comparison.csv');sweep=read('validation_threshold_sweep.csv')
    test=read('test_metrics.csv');r,default,base=[test.iloc[i] for i in range(3)];winner=r.model
    pr=read('test_pr_curve.csv');roc=read('test_roc_curve.csv');cal=read('test_calibration.csv');boot=read('test_bootstrap_intervals.csv');wl=read('test_alert_workload.csv')
    fig,ax=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    src=balance.iloc[0];clean=balance.iloc[-1]
    a=np.arange(2);w=.34
    ax[0].bar(a-w/2,[src.legitimate,clean.legitimate],w,color=GRAY,label='Genuine')
    ax[0].bar(a+w/2,[src.fraud,clean.fraud],w,color=TEAL,label='Fraud')
    ax[0].set(yscale='log',xticks=a,xticklabels=['Original','Deduplicated'],ylabel='Transaction count (log scale)',title='Rare fraud class');ax[0].legend()
    for bars in ax[0].containers:ax[0].bar_label(bars,fmt='%.0f',padding=3,fontsize=9)
    ax[1].barh(['Original rows','Exact repeats removed','Retained'],[src.rows,balance.iloc[1].rows,clean.rows],color=[BLUE,ORANGE,TEAL]);ax[1].invert_yaxis()
    for i,v in enumerate([src.rows,balance.iloc[1].rows,clean.rows]):ax[1].text(v+1500,i,f'{v:,}',va='center')
    ax[1].set(xlim=(0,src.rows*1.19),title='Data quality and exact repeats',xlabel='Rows')
    fig.suptitle('Real transaction data | 0.172% original fraud prevalence',weight='bold');save(fig,'01_source_and_cleaning.png')
    fig,ax=plt.subplots(2,1,figsize=(12,6),sharex=True,layout='constrained')
    colors={'train':TEAL,'validation':BLUE,'test':ORANGE}
    # An hour can straddle a split boundary; stack, rather than overlay, partial-hour counts.
    hours=np.arange(hour.hour.min(),hour.hour.max()+1)
    volume=np.zeros(len(hours));fraud_count=np.zeros(len(hours))
    for k in ['train','validation','test']:
        d=hour[hour.split.eq(k)].set_index('hour').reindex(hours,fill_value=0)
        ax[0].bar(hours,d.transactions,bottom=volume,color=colors[k],alpha=.85,label=k.title(),width=.85)
        ax[1].bar(hours,d.frauds,bottom=fraud_count,color=colors[k],alpha=.85,width=.85)
        volume+=d.transactions.to_numpy();fraud_count+=d.frauds.to_numpy()
    ax[0].set(ylabel='All transactions',title='Transaction volume by elapsed hour');ax[0].legend(ncols=3)
    ax[1].set(ylabel='Fraud labels',xlabel='Hours since first source transaction',title='Fraud counts vary across time blocks')
    fig.suptitle('Chronological split | exact time ties remain together',weight='bold');save(fig,'02_chronological_split.png')
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
    a=np.arange(3);ax.bar(a,spl.legitimate,color=GRAY,label='Genuine');ax.bar(a,spl.frauds,bottom=spl.legitimate,color=TEAL,label='Fraud')
    for i,x in spl.iterrows():ax.text(i,x.n+2500,f'{x.n:,} rows\n{x.frauds} fraud ({x.fraud_rate:.3%})',ha='center',weight='bold',fontsize=10)
    ax.set(xticks=a,xticklabels=spl.split.str.title(),ylim=(0,spl.n.max()*1.2),ylabel='Transactions',title='Natural class balance in each holdout');ax.legend();save(fig,'03_split_class_balance.png')
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    a=np.arange(len(samp));ax.bar(a-.18,samp.legitimate,.36,label='Genuine',color=GRAY);ax.bar(a+.18,samp.fraud,.36,label='Fraud',color=TEAL)
    ax.set(yscale='log',xticks=a,xticklabels=['Original training','Undersampled training'],ylabel='Count (log scale)',title='Undersampling affects training only');ax.legend()
    for b in ax.containers:ax.bar_label(b,fmt='%.0f',padding=3)
    save(fig,'04_training_resampling.png')
    fig,ax=plt.subplots(figsize=(10,5.6),layout='constrained')
    c=cv.sort_values('average_precision');bars=ax.barh(c.model,c.average_precision,color=[TEAL if p else GRAY for p in c.selected]);ax.bar_label(bars,labels=[f'{v:.4f}' for v in c.average_precision],padding=4)
    ax.set(xlim=(0,min(1.15,max(c.average_precision)*1.2)),xlabel='Average precision (validation)',title='Model selection on validation ranking, not accuracy');save(fig,'05_validation_model_comparison.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    best=sweep[sweep.chosen].iloc[0]
    # Use alerts for workload tradeoff; remove all-negative sentinel.
    k=sweep[sweep.alerts.gt(0)].sort_values('alerts')
    ax[0].plot(k.alerts,k.precision,color=BLUE,label='Precision');ax[0].plot(k.alerts,k.recall,color=ORANGE,label='Recall');ax[0].plot(k.alerts,k.f2,color=TEAL,label='F2')
    ax[0].axvline(best.alerts,color=NAVY,ls='--',label='Chosen F2 point');ax[0].set(xscale='log',xlabel='Validation alerts (log scale)',ylabel='Metric',ylim=(0,1.03),title='Recall-weighted validation cutoff');ax[0].legend(fontsize=9)
    ax[1].scatter(k.recall,k.precision,color=BLUE,s=5,alpha=.45);ax[1].scatter(best.recall,best.precision,color=ORANGE,s=70,label=f'Chosen F2 {best.f2:.3f}');ax[1].set(xlim=(0,1),ylim=(0,1.03),xlabel='Recall',ylabel='Precision',title='Validation precision vs recall');ax[1].legend()
    save(fig,'06_validation_threshold.png')
    fig,ax=plt.subplots(1,3,figsize=(13,4.7),layout='constrained')
    for a,row,title in zip(ax,[r,default,base],['Validation cutoff','Default cutoff 0.5','Majority baseline']):confusion(a,row,title)
    fig.suptitle('Later test period | confusion matrices (log color scale)',weight='bold');save(fig,'07_test_confusion_matrices.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    prplot(ax[0],pr,r,winner,base);ax[0].set_title('Precision–recall | priority metric')
    q=roc[roc.model.eq(winner)];ax[1].plot(q.fpr,q.tpr,color=TEAL,label=f'AUC {r.roc_auc:.3f}');ax[1].plot([0,1],[0,1],ls='--',color=GRAY,label='Chance')
    ax[1].scatter(1-r.specificity,r.recall,color=ORANGE,label='Validation cutoff');ax[1].set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate',ylabel='True positive rate',title='ROC curve');ax[1].legend(loc='lower right')
    save(fig,'08_test_pr_roc.png')
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    cols=['accuracy','balanced_accuracy','precision','recall','f1','f2'];x=np.arange(len(cols))
    for i,(row,label,color) in enumerate(zip([r,default,base],['Validation cutoff','Default 0.5','Majority baseline'],[TEAL,BLUE,GRAY])):
        ax.bar(x+(i-1)*.24,[row[k] for k in cols],.24,label=label,color=color)
    ax.set(xticks=x,xticklabels=['Accuracy','Balanced\naccuracy','Precision','Recall','F1','F2'],ylim=(0,1.06),title='Accuracy is not sufficient for rare-fraud detection');pct(ax);ax.legend(ncols=3,fontsize=9);save(fig,'09_test_metric_tradeoffs.png')
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    p=boot[boot.metric.ne('brier')].iloc[::-1];ax.errorbar(p.observed,p.metric.str.replace('_',' ').str.title(),xerr=[p.observed-p.lower_95,p.upper_95-p.observed],fmt='o',color=TEAL,capsize=4)
    ax.set(xlim=(0,1.03),xlabel='Observed metric and 95% row-bootstrap percentile interval',title='Conditional test uncertainty (row dependence unknown)');save(fig,'10_test_uncertainty.png')
    fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for label,d in cal.groupby('model',sort=False):
        ax[0].plot(d.mean_score,d.observed_fraud_rate,marker='o',label=label,color=TEAL if label==winner else GRAY)
    ax[0].plot([0,1],[0,1],color=ORANGE,ls='--',label='Perfect calibration reference');ax[0].set(xlim=(0,1),ylim=(0,1),xlabel='Average model score',ylabel='Observed fraud rate',title='Diagnostic calibration (not validated probabilities)');ax[0].legend(fontsize=8)
    a=np.arange(3);ax[1].bar(a,wl.fraud_alerts,color=TEAL,label='Fraud alerts');ax[1].bar(a,wl.legitimate_alerts,bottom=wl.fraud_alerts,color=GRAY,label='Genuine alerts')
    ax[1].set(xticks=a,xticklabels=['Validation\ncutoff','Default\n0.5','Majority'],ylabel='Alert volume',title='Later-period alert workload');ax[1].legend()
    save(fig,'11_calibration_and_workload.png')
    fig=plt.figure(figsize=(15,10),facecolor=BG,layout='constrained');g=fig.add_gridspec(4,4,height_ratios=[.35,.65,1.8,1.7])
    ax=fig.add_subplot(g[0,:]);ax.axis('off');ax.text(0,0.75,'Credit card fraud detection',fontsize=30,weight='bold');ax.text(0,.08,'ULB / WORLDLINE REAL TRANSACTIONS  •  CHRONOLOGICAL HOLDOUT  •  EDUCATIONAL BENCHMARK',fontsize=12,color=GRAY)
    for i,(title,value,sub) in enumerate([('Source transactions',f'{quality["source_shape"][0]:,}',f'{quality["source_frauds"]} labeled frauds'),('Test average precision',f'{r.average_precision:.3f}',f'Prior {base.average_precision:.4f}'),('Fraud recall',f'{r.recall:.1%}',f'{r.tp}/{r.frauds} detected'),('Alert precision',f'{r.precision:.1%}',f'{r.fp:,} genuine alerts')]):
        a=fig.add_subplot(g[1,i]);a.set_facecolor('white');a.set(xticks=[],yticks=[]);[sp.set_visible(False) for sp in a.spines.values()];a.text(.04,.82,title,transform=a.transAxes,weight='bold',fontsize=12);a.text(.04,.32,value,transform=a.transAxes,weight='bold',fontsize=28,color=TEAL);a.text(.04,.08,sub,transform=a.transAxes,color=GRAY,fontsize=10)
    a=fig.add_subplot(g[2,:2]);prplot(a,pr,r,winner,base);a.set_title('Untouched later period | precision–recall',loc='left')
    a=fig.add_subplot(g[2,2:]);confusion(a,r,'Chosen validation cutoff | log color scale')
    a=fig.add_subplot(g[3,:2]);cols=['precision','recall','f1'];x=np.arange(3)
    for i,(row,label,color) in enumerate(zip([r,default,base],['Chosen cutoff','Default 0.5','Majority baseline'],[TEAL,BLUE,GRAY])):a.bar(x+(i-1)*.24,[row[k] for k in cols],.24,color=color,label=label)
    a.set(xticks=x,xticklabels=['Precision','Recall','F1'],ylim=(0,1.05),title='Threshold trade-off');pct(a);a.legend(fontsize=9)
    a=fig.add_subplot(g[3,2:]);a.axis('off');a.text(0,.95,'Interpretation',weight='bold',fontsize=17);a.text(0,.76,f'{winner}\nSelected on validation average precision.',fontsize=13,weight='bold',color=TEAL,va='top')
    a.text(0,.5,f'{r.tp:,} fraud alerts; {r.fn:,} missed frauds.\n{r.fp:,} legitimate transactions flagged.\nTest fraud prevalence: {r.prevalence:.3%}.',fontsize=13,va='top')
    a.text(0,.19,'Historical two-day data; no verified card IDs, label delays,\nproduction calibration or prospective external validation.',fontsize=11,va='top')
    save(fig,'12_credit_card_fraud_overview.png')
    print('Saved 12 diagnostic figures.',flush=True)
if __name__=='__main__':main()
