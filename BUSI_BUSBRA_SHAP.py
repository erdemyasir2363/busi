"""Replay frozen models; exact empirical marginal Shapley values, no shap dependency."""
from pathlib import Path
from datetime import datetime
from math import factorial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import BUSI_BUSBRA_FINAL_HOLDOUT as h
HOLDOUT_DIR = None
SEED=42
BACKGROUND=100

def exact_values(model,a,b):
    k=a.shape[1]; n=len(a); values=np.zeros((n,1<<k))
    for mask in range(1<<k):
        cols=[j for j in range(k) if mask & (1<<j)]
        for i in range(0,n,16):
            x=a[i:i+16]; z=np.tile(b,(len(x),1))
            if cols: z[:,cols]=np.repeat(x[:,cols],len(b),axis=0)
            values[i:i+len(x),mask]=model.decision_function(z).reshape(len(x),len(b)).mean(axis=1)
    phi=np.zeros_like(a,dtype=float)
    for j in range(k):
        for mask in range(1<<k):
            if mask & (1<<j): continue
            s=bin(mask).count('1'); w=factorial(s)*factorial(k-s-1)/factorial(k)
            phi[:,j]+=w*(values[:,mask|(1<<j)]-values[:,mask])
    return phi,values[:,0]

def plot(a,phi,names,ds,c,out):
    order=np.argsort(-np.abs(phi).mean(axis=0)); rng=np.random.default_rng(SEED)
    fig,ax=plt.subplots(figsize=(13,max(4,0.55*len(names)+2)))
    for row,j in enumerate(order):
        v=phi[:,j]; lo,hi=np.percentile(a[:,j],[5,95]); color=np.clip((a[:,j]-lo)/(hi-lo),0,1) if hi>lo else np.full(len(v),.5)
        # Stack points in horizontal bins, with deterministic random ordering.
        span=np.ptp(v); bins=np.floor((v-v.min())/(span or 1)*45).astype(int); offsets=np.zeros(len(v))
        for bb in np.unique(bins):
            ids=rng.permutation(np.flatnonzero(bins==bb)); m=len(ids); offsets[ids]=(np.arange(m)-(m-1)/2)*min(.055,.65/max(m,1))
        sc=ax.scatter(v,row+offsets,c=color,cmap='coolwarm',vmin=0,vmax=1,s=12,alpha=.85,linewidths=0)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(np.array(names)[order]); ax.invert_yaxis(); ax.axvline(0,color='gray',lw=.8); ax.set_xlabel('SHAP value (SVM decision score)' if c=='SVM' else 'SHAP value (malignant log-odds)'); ax.set_title(f'{ds} – Proposed pipeline + {c}')
    cb=fig.colorbar(sc,ax=ax,pad=.02,ticks=[0,1]); cb.ax.set_yticklabels(['Low','High']); cb.set_label('Feature value (within-feature scale)'); fig.tight_layout(); fig.savefig(out/f'{ds}_SHAP_beeswarm_600dpi.png',dpi=600,facecolor='white'); plt.close(fig)

def main():
    dirs=list(h.BUSI_RUN.parent.glob('FINAL_HOLDOUT_*')); src=Path(HOLDOUT_DIR) if HOLDOUT_DIR else (dirs[0] if len(dirs)==1 else None)
    if src is None: raise ValueError('Set HOLDOUT_DIR: '+str(dirs))
    pred=pd.read_csv(src/'predictions.csv'); features=pd.read_csv(src/'features.csv'); perf=pd.read_csv(src/'performance.csv')
    out=src/('SHAP_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); out.mkdir(); audits=[]; tables=[]
    for ds,k,c in [('BUSI',5,'SVM'),('BUS-BRA',10,'LR')]:
        print(ds,'replaying proposed model',flush=True)
        raw,X,y,g,d,t=h.load(ds); xd=X.iloc[d].reset_index(drop=True); yd=y[d]; gd=None if g is None else g[d]
        fs,fit=h.fit_comparison(xd,yd,gd,'proposed',k,h.cv_splits(xd,yd,gd,3)); model,tuning=fit[c]; a=fs.transform(X.iloc[t]); train=fs.transform(xd); yt=y[t]
        def select(df): return df[(df.dataset==ds)&(df.method=='proposed')&(df.budget==k)&(df.model==c)]
        q=select(pred); f=select(features); p=select(perf)
        if len(q)!=len(t) or not q.row.is_unique or set(q.row)!=set(t): raise ValueError('Test rows mismatch')
        q=q.set_index('row').loc[t]; score=h.scores(model,a); auc=roc_auc_score(yt,score)
        if list(fs.selected)!=f.feature.tolist() or len(p)!=1 or not np.array_equal(q.label,yt) or not np.allclose(score,q.score,rtol=1e-7,atol=1e-8) or not np.array_equal(model.predict(a),q.prediction) or not np.isclose(auc,p.ROC_AUC.iloc[0]) or not np.isclose(tuning,p.tuning_AUC.iloc[0]): raise ValueError('Replay mismatch '+ds)
        if list(model.classes_)!=[0,1]: raise ValueError('Class order mismatch')
        idx=np.random.default_rng(SEED).choice(len(train),min(BACKGROUND,len(train)),replace=False); b=train[idx]; names=list(fs.selected)
        if c=='SVM': phi,base=exact_values(model,a,b)
        else: phi=(a-b.mean(axis=0))*model.coef_[0]; base=np.full(len(a),model.decision_function(b).mean())
        target=model.decision_function(a); err=float(np.max(np.abs(base+phi.sum(axis=1)-target)))
        if err>1e-7: raise ValueError('SHAP additivity mismatch')
        tab=pd.DataFrame({'dataset':ds,'model':c,'feature':names,'mean_abs_SHAP':np.abs(phi).mean(axis=0),'mean_SHAP':phi.mean(axis=0)}).sort_values('mean_abs_SHAP',ascending=False); tab.insert(0,'rank',range(1,k+1)); tables.append(tab)
        detail=pd.DataFrame(phi,columns=names); detail.insert(0,'row',t); detail['label']=yt; detail['base_value']=base; detail['decision_score']=target; detail.to_csv(out/f'{ds}_SHAP_values.csv',index=False)
        pd.DataFrame(a,columns=names).assign(row=t).to_csv(out/f'{ds}_feature_values.csv',index=False); pd.DataFrame({'row':np.asarray(d)[idx]}).to_csv(out/f'{ds}_background_rows.csv',index=False)
        plot(a,phi,names,ds,c,out); audits.append(dict(dataset=ds,model=c,replay='OK',AUC=auc,background=len(b),test_images=len(a),max_additivity_error=err,output='decision_score' if c=='SVM' else 'log_odds',seed=SEED)); print(tab.to_string(index=False),flush=True)
    pd.concat(tables).to_csv(out/'SHAP_summary.csv',index=False); pd.DataFrame(audits).to_csv(out/'SHAP_audit.csv',index=False); print('Completed:',out)
if __name__=='__main__': main()
