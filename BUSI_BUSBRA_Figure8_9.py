"""Run alongside BUSI_BUSBRA_FINAL_HOLDOUT.py in sklearn 1.6.1 environment."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
import BUSI_BUSBRA_FINAL_HOLDOUT as h

# Set this to the directory containing the six final holdout CSV files.
HOLDOUT_DIR = None
# If needed set h.BRA_RUN to the exact original BUS-BRA run directory.
LABELS={'without_lasso':'Without LASSO','corr_rfe':'Correlation + RFE','rfe':'RFE-only','shape_rfe':'Shape + RFE','without_corr':'Without correlation','mi_rfe':'MI + RFE','without_mi':'Without MI'}

def plot_curves(df,ds,out,calibrated=False):
    fig,axs=plt.subplots(2,2,figsize=(11,8)) if calibrated else plt.subplots(1,2,figsize=(11,4.3))
    ax=axs.ravel(); thresholds=np.linspace(.01,.99,99)
    for m,k,c in h.TOP[ds]:
        q=df[(df.dataset==ds)&(df.method==m)&(df.budget==k)&(df.model==c)].sort_values('row')
        assert len(q)==(129 if ds=='BUSI' else 375) and q.row.is_unique
        y=q.label.to_numpy(); s=q.score.to_numpy(); name=f'{LABELS[m]} / {c} ({k})'
        f,t,_=roc_curve(y,s); p,r,_=precision_recall_curve(y,s)
        ax[0].plot(f,t,label=f'{name}: {roc_auc_score(y,s):.4f}'); ax[1].step(r,p,where='post',label=f'{name}: {average_precision_score(y,s):.4f}')
        if calibrated:
            prob=q.probability.to_numpy(); obs,mean=calibration_curve(y,prob,n_bins=5,strategy='quantile')
            ax[2].plot(mean,obs,'o-',label=name)
            nb=[np.mean((prob>=v)&(y==1))-np.mean((prob>=v)&(y==0))*v/(1-v) for v in thresholds]
            ax[3].plot(thresholds,nb,label=name)
    ax[0].plot([0,1],[0,1],'--',color='gray',linewidth=.8); ax[1].axhline(y.mean(),ls='--',color='gray',linewidth=.8,label='Prevalence')
    settings=[('ROC curves','False positive rate','True positive rate'),('Precision–recall curves','Recall','Precision')]
    if calibrated:
        ax[2].plot([0,1],[0,1],'--',color='gray',label='Perfect calibration'); ax[3].axhline(0,ls='--',color='gray',label='Treat none'); ax[3].plot(thresholds,y.mean()-(1-y.mean())*thresholds/(1-thresholds),'--',color='black',label='Treat all'); ax[3].set_ylim(-.1,.4)
        settings += [('Calibration curves','Mean predicted probability','Observed malignant fraction'),('Decision curve analysis','Threshold probability','Net benefit')]
    for i,(a,(title,xl,yl)) in enumerate(zip(ax,settings)):
        a.set(title=f'({chr(97+i)}) {title}',xlabel=xl,ylabel=yl,xlim=(0,1)); a.grid(alpha=.15); a.legend(fontsize=7,loc='best',frameon=True)
        if i<3:a.set_ylim(0,1.03)
    fig.tight_layout(); fig.savefig(out,dpi=600,facecolor='white'); plt.close(fig)

def main():
    dirs=sorted(h.BUSI_RUN.parent.glob('FINAL_HOLDOUT_*'))
    src=Path(HOLDOUT_DIR) if HOLDOUT_DIR else (dirs[0] if len(dirs)==1 else None)
    if src is None: raise ValueError('Set HOLDOUT_DIR to exact final holdout folder')
    pred=pd.read_csv(src/'predictions.csv'); out=src/'calibrated_figures'; out.mkdir(exist_ok=True)
    records=[]; metrics=[]
    for ds in h.TOP:
        raw,X,y,g,d,t=h.load(ds); xd=X.iloc[d].reset_index(drop=True); yd=y[d]; gd=None if g is None else g[d]; folds=h.cv_splits(xd,yd,gd,3)
        for m,k,c in h.TOP[ds]:
            print(ds,m,k,c,flush=True)
            fs,fit=h.fit_comparison(xd,yd,gd,m,k,folds); model=fit[c][0]; oof=np.full(len(d),np.nan)
            for tr,va in folds:
                sel=h.ControlledSelector(h.METHODS[m],k).fit(xd.iloc[tr],yd[tr]); est=clone(model).fit(sel.transform(xd.iloc[tr]),yd[tr]); oof[va]=h.scores(est,sel.transform(xd.iloc[va]))
            assert np.isfinite(oof).all()
            cal=LogisticRegression(C=1e6,solver='lbfgs',max_iter=5000).fit(oof.reshape(-1,1),yd)
            score=h.scores(model,fs.transform(X.iloc[t])); q=pred[(pred.dataset==ds)&(pred.method==m)&(pred.budget==k)&(pred.model==c)].set_index('row').loc[t].reset_index()
            if not np.array_equal(q.label.to_numpy(),y[t]) or not np.allclose(score,q.score,rtol=1e-7,atol=1e-8): raise ValueError('Original score replay mismatch')
            q['probability']=cal.predict_proba(score.reshape(-1,1))[:,1]; records.append(q)
            metrics.append(dict(dataset=ds,method=m,budget=k,model=c,raw_AUC=roc_auc_score(y[t],score),calibrated_AUC=roc_auc_score(y[t],q.probability),calibrated_AP=average_precision_score(y[t],q.probability),Brier=brier_score_loss(y[t],q.probability)))
        df=pd.concat(records,ignore_index=True); plot_curves(df,ds,out/f'{ds}_four_panels_600dpi.png',True)
        df.to_csv(out/'calibrated_predictions.csv',index=False); pd.DataFrame(metrics).to_csv(out/'calibration_metrics.csv',index=False)
if __name__=='__main__':main()
