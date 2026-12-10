"""Run beside BUSI_BUSBRA_FINAL_HOLDOUT.py; original sklearn environment."""
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import BUSI_BUSBRA_FINAL_HOLDOUT as h

HOLDOUT_DIR = None  # Set exact FINAL_HOLDOUT directory if multiple exist.
REPEATS = 100
SEED = 42

def main():
    dirs = list(h.BUSI_RUN.parent.glob('FINAL_HOLDOUT_*'))
    src = Path(HOLDOUT_DIR) if HOLDOUT_DIR else (dirs[0] if len(dirs)==1 else None)
    if src is None:
        raise ValueError('Set HOLDOUT_DIR to exact folder: '+str(dirs))
    pred = pd.read_csv(src/'predictions.csv')
    features = pd.read_csv(src/'features.csv')
    perf = pd.read_csv(src/'performance.csv')
    out = src / ('PERMUTATION_IMPORTANCE_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    tables=[]; repeats=[]; audits=[]
    for ds,k,c in [('BUSI',5,'SVM'),('BUS-BRA',10,'LR')]:
        print(ds, 'replaying proposed model', flush=True)
        raw,X,y,g,d,t=h.load(ds)
        xd=X.iloc[d].reset_index(drop=True); yd=y[d]; gd=None if g is None else g[d]
        fs,fit=h.fit_comparison(xd,yd,gd,'proposed',k,h.cv_splits(xd,yd,gd,3))
        model,tuning=fit[c]; a=fs.transform(X.iloc[t]); yt=y[t]
        def select(df):
            return df[(df.dataset==ds)&(df.method=='proposed')&(df.budget==k)&(df.model==c)]
        q=select(pred); f=select(features); p=select(perf)
        if len(q)!=len(t) or not q.row.is_unique or set(q.row)!=set(t): raise ValueError('Test rows mismatch')
        q=q.set_index('row').loc[t]
        score=h.scores(model,a); base=roc_auc_score(yt,score)
        if list(fs.selected)!=f.feature.tolist() or len(p)!=1 or not np.array_equal(q.label,yt) or not np.allclose(score,q.score,rtol=1e-7,atol=1e-8) or not np.array_equal(model.predict(a),q.prediction) or not np.isclose(base,p.ROC_AUC.iloc[0]) or not np.isclose(tuning,p.tuning_AUC.iloc[0]):
            raise ValueError('Original holdout replay mismatch: '+ds)
        rng=np.random.default_rng(SEED)
        permutations=[rng.permutation(len(t)) for _ in range(REPEATS)]
        rows=[]
        for j,name in enumerate(fs.selected):
            vals=[]
            for r,perm in enumerate(permutations):
                b=a.copy(); b[:,j]=a[perm,j]
                delta=base-roc_auc_score(yt,h.scores(model,b)); vals.append(delta)
                repeats.append(dict(dataset=ds,feature=name,repeat=r+1,importance=delta))
            rows.append(dict(dataset=ds,model=c,feature=name,mean_importance=np.mean(vals),SD=np.std(vals,ddof=1)))
        tab=pd.DataFrame(rows).sort_values('mean_importance',ascending=False,kind='stable').reset_index(drop=True)
        tab.insert(0,'rank',np.arange(1,len(tab)+1)); tables.append(tab)
        audits.append(dict(dataset=ds,model=c,features=k,test_images=len(t),baseline_AUC=base,tuning_AUC=tuning,replay='OK',repeats=REPEATS,seed=SEED,permutation_unit='image',model_params=str(model.get_params())))
        tab.to_csv(out/f'{ds}_PI_table.csv',index=False)
        fig,ax=plt.subplots(figsize=(12,max(3.8,.43*k+1.8)))
        ax.barh(tab.feature,tab.mean_importance,xerr=tab.SD,capsize=3); ax.invert_yaxis(); ax.axvline(0,color='black',lw=.8)
        ax.set_xlabel('Decrease in ROC-AUC (mean ± SD)'); ax.set_title(f'{ds}: Proposed pipeline + {c}'); fig.tight_layout(); fig.savefig(out/f'{ds}_PI_600dpi.png',dpi=600,facecolor='white'); plt.close(fig)
        print(tab.to_string(index=False),flush=True)
    pd.concat(tables,ignore_index=True).to_csv(out/'PI_tables.csv',index=False)
    pd.DataFrame(repeats).to_csv(out/'PI_repeats.csv',index=False)
    pd.DataFrame(audits).to_csv(out/'PI_audit.csv',index=False)
    print('Completed:',out,flush=True)

if __name__=='__main__': main()
