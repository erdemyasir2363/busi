#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Frozen holdout re-evaluation; no test-based tuning."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split, GridSearchCV
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef, confusion_matrix, brier_score_loss, RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.calibration import CalibrationDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
SEED=42
FOLDS=(3,5,10)
COUNTS=(5,10,20,40,60,80,100)

def cv_splits(X,y,g,k):
    cv=StratifiedKFold(k,shuffle=True,random_state=SEED) if g is None else StratifiedGroupKFold(k,shuffle=True,random_state=SEED)
    splits=list(cv.split(X,y,g))
    for tr,va in splits:
        if len(np.unique(y[tr]))!=2 or len(np.unique(y[va]))!=2: raise ValueError('CV fold lacks a class')
        if g is not None and set(g[tr])&set(g[va]): raise RuntimeError('Group leakage')
    return splits

def metrics(y,p):
    pred=(p>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(AUC=roc_auc_score(y,p),AP=average_precision_score(y,p),Accuracy=accuracy_score(y,pred),BalancedAccuracy=balanced_accuracy_score(y,pred),F1=f1_score(y,pred,zero_division=0),MCC=matthews_corrcoef(y,pred),Sensitivity=tp/(tp+fn),Specificity=tn/(tn+fp),Brier=brier_score_loss(y,p),TN=tn,FP=fp,FN=fn,TP=tp)

def classifier(): return LogisticRegression(solver='liblinear',class_weight='balanced',max_iter=5000,random_state=SEED)

BASE_DIR = Path(r"C:\Users\bahad\OneDrive\Masaüstü\AKADEMİK\AKADEMİK FAALİYETLER\DERGİ ÇALIŞMALARI\Diagnostic\BUSBRA")
RAW_FILE = BASE_DIR / 'BUS_BRA_RESULTS_FINAL' / '01_raw_radiomics_features.xlsx'
SPLIT_FILE = BASE_DIR / 'BUS_BRA_RESULTS_FINAL' / '00_BUSBRA_case_split.csv'
OUTPUT_DIR = BASE_DIR / 'BUS_BRA_REVIEWER_RESULTS'
INNER_FOLDS = 3
FINAL_TEST = False
from itertools import combinations
from time import perf_counter
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_curve
from scipy.stats import binomtest

PRIMARY_CV = 5
PERFORMANCE_FOLDS = (5,)  # optionally (3,5,10); decide before inspecting results
BUDGETS = (5,10)
RFE_STEP = 0.1
LASSO_C = 0.1
BOOTSTRAPS = 2000
# The original performance branch must be verified against the submitted manuscript.
PROPOSED = ('variance','corr','mi','lasso','rfe')
METHODS = {'all':(), 'shape':('shape',), 'lasso':('lasso',), 'rfe':('rfe',),
           'mi':('mi',), 'mi_rfe':('mi','rfe'), 'proposed':PROPOSED}
for stage in PROPOSED:
    METHODS['without_'+stage]=tuple(x for x in PROPOSED if x!=stage)

class Infeasible(ValueError): pass

class ControlledSelector:
    def __init__(self, stages, k=None): self.stages=stages; self.k=k
    def fit(self,X,y):
        self.names=np.asarray(X.columns); self.imp=SimpleImputer(strategy='median',keep_empty_features=True)
        a=self.imp.fit_transform(X); self.scale=StandardScaler().fit(a); z=self.scale.transform(a)
        idx=np.arange(a.shape[1]); self.audit={'input':len(idx)}
        for stage in self.stages:
            if stage=='shape': idx=idx[np.array(['_shape' in n for n in self.names[idx]])]
            elif stage=='nonshape': idx=idx[np.array(['_shape' not in n for n in self.names[idx]])]
            elif stage=='variance': idx=idx[np.var(a[:,idx],axis=0)>0]
            elif stage=='corr':
                c=pd.DataFrame(z[:,idx]).corr().abs().to_numpy(); idx=idx[~(np.triu(c,1)>.90).any(axis=0)]
            elif stage=='mi':
                score=mutual_info_classif(z[:,idx],y,random_state=SEED); idx=idx[np.argsort(-score,kind='stable')[:(self.k if self.stages==('mi',) and self.k else 200)]]
            elif stage=='lasso':
                m=LogisticRegression(penalty='l1',solver='liblinear',C=LASSO_C,class_weight='balanced',max_iter=5000,random_state=SEED).fit(z[:,idx],y)
                coef=np.abs(m.coef_[0]); order=np.argsort(-coef,kind='stable'); idx=idx[order[coef[order]>1e-10]]
            elif stage=='rfe':
                if self.k is None: raise ValueError('RFE requires budget')
                if len(idx)<self.k: raise Infeasible(f'RFE needs {self.k}; available {len(idx)}')
                if len(idx)>self.k:
                    r=RFE(RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=SEED,n_jobs=1),n_features_to_select=self.k,step=RFE_STEP).fit(z[:,idx],y); idx=idx[r.support_]
            self.audit[stage]=len(idx)
            if not len(idx): raise Infeasible('No features after '+stage)
        if self.k is not None and 'rfe' not in self.stages:
            if len(idx)<self.k: raise Infeasible(f'Budget {self.k}; available {len(idx)}')
            if len(idx)>self.k:
                if self.stages[-1:] == ('lasso',): idx=idx[:self.k]
                else: raise Infeasible('No defined matched-budget rule')
        self.idx=idx; self.selected=self.names[idx]; self.audit['selected']=len(idx); return self
    def transform(self,X): return self.scale.transform(self.imp.transform(X))[:,self.idx]

def configs():
    yield 'all',None; yield 'shape',None; yield 'lasso',None; yield 'without_rfe',None
    for k in BUDGETS:
        for m in ('lasso','rfe','mi','mi_rfe','proposed','without_variance','without_corr','without_mi','without_lasso'):
            yield m,k

def models():
    return {'LR':[LogisticRegression(C=c,solver='liblinear',class_weight='balanced',max_iter=5000,random_state=SEED) for c in (.01,.1,1)],
            'RF':[RandomForestClassifier(n_estimators=200,max_depth=d,min_samples_leaf=5,class_weight='balanced',random_state=SEED,n_jobs=1) for d in (3,6,None)],
            'SVM':[SVC(C=c,kernel='rbf',class_weight='balanced',probability=False,random_state=SEED) for c in (.1,1,10)]}

def scores(m,a):
    if hasattr(m,'predict_proba'): return m.predict_proba(a)[:,1]
    return m.decision_function(a)

def evaluate(m,a,y):
    p=scores(m,a); pred=m.predict(a); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(AUC=roc_auc_score(y,p),AP=average_precision_score(y,p),Accuracy=accuracy_score(y,pred),BalancedAccuracy=balanced_accuracy_score(y,pred),F1=f1_score(y,pred,zero_division=0),MCC=matthews_corrcoef(y,pred),Sensitivity=tp/(tp+fn),Specificity=tn/(tn+fp))

def fit_comparison(X,y,g,method,k,inner):
    # Shared selection fits across classifiers and hyperparameters, within each inner fold.
    parts=[]
    for tr,va in inner:
        fs=ControlledSelector(METHODS[method],k).fit(X.iloc[tr],y[tr]); parts.append((fs.transform(X.iloc[tr]),y[tr],fs.transform(X.iloc[va]),y[va]))
    fs=ControlledSelector(METHODS[method],k).fit(X,y); a=fs.transform(X)
    fitted={}
    for name,candidates in models().items():
        means=[]
        for candidate in candidates:
            means.append(np.mean([roc_auc_score(yv,scores(clone(candidate).fit(at,yt),av)) for at,yt,av,yv in parts]))
        best=int(np.argmax(means)); fitted[name]=(clone(candidates[best]).fit(a,y),float(means[best]))
    return fs,fitted


METHODS.update(shape_rfe=('shape','rfe'), nonshape=('nonshape',), nonshape_rfe=('nonshape','rfe'), corr_rfe=('corr','rfe'), without_rfe_topk=PROPOSED[:-1])
base_configs = configs
def configs():
    yield from base_configs()
    yield 'nonshape',None
    yield 'shape_rfe',5
    for k in BUDGETS:
        for m in ('nonshape_rfe','corr_rfe','without_rfe_topk'): yield m,k


from sklearn.metrics import precision_score, precision_recall_curve
from datetime import datetime
BUSI_RUN = Path(r"C:\Users\bahad\OneDrive\Masaüstü\AKADEMİK\AKADEMİK FAALİYETLER\DERGİ ÇALIŞMALARI\Diagnostic\05.12.2026_busi\BUSI_run_20261205_204509_570866")
BRA_RUN = None  # set exact BUS_BRA_run folder if more than one exists
TOP = {'BUSI':[('without_lasso',5,'SVM'),('corr_rfe',5,'SVM'),('rfe',10,'SVM'),('corr_rfe',10,'SVM'),('shape_rfe',5,'SVM')], 'BUS-BRA':[('without_corr',10,'LR'),('rfe',10,'LR'),('mi_rfe',10,'LR'),('rfe',10,'SVM'),('without_mi',10,'LR')]}
B=2000

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(ds):
    if ds=='BUSI':
        src=BUSI_RUN; rawpath=src/'01_raw_radiomics_features.xlsx'; keys=['class_name','image_name']; g=None
    else:
        candidates=list(OUTPUT_DIR.glob('BUS_BRA_run_*')); src=Path(BRA_RUN) if BRA_RUN else (candidates[0] if len(candidates)==1 else None)
        if src is None: raise ValueError('Set BRA_RUN to exact run folder: '+str(candidates))
        rawpath=RAW_FILE; keys=['image_id']; g=True
    proto=json.loads((src/'protocol.json').read_text(encoding='utf-8'))
    if proto['holdout_evaluated'] or proto['sklearn']!=sklearn.__version__ or proto['seed']!=42 or proto['inner']!=3: raise ValueError('Protocol mismatch')
    if digest(rawpath)!=proto['raw_sha256']: raise ValueError('Raw hash mismatch')
    expected='48bc134a2163c1eee2cf5f6d771e1dc67c74b7011d4c63a00759e0878ec25669' if ds=='BUSI' else '2643e866fd7b45a48873695a892f062a66d9efdc6b2db5c3b094a5de6298a19c'
    if digest(src/'split.csv' if ds=='BUSI' else SPLIT_FILE)!=expected: raise ValueError('Original split hash mismatch')
    raw=pd.read_excel(rawpath,dtype={'image_id':str,'case_id':str}); sp=pd.read_csv(src/'split.csv',dtype={'image_id':str,'case_id':str})
    j=raw[keys].merge(sp,on=keys,how='left',validate='one_to_one',sort=False)
    if len(sp)!=len(raw) or not j['set'].isin(['Development','Independent Test']).all(): raise ValueError('Split mismatch')
    if g is not None:
        if not j.case_id.eq(raw.case_id).all() or not j.label.eq(raw.label).all(): raise ValueError('Case/label mismatch')
        g=raw.case_id.to_numpy()
    else:
        if not raw.class_name.map({'benign':0,'malignant':1}).eq(raw.label).all(): raise ValueError('Label mismatch')
    cols=[c for c in raw if c.startswith(('original_','wavelet-','log-'))]
    if len(cols)!=753: raise ValueError('Feature count mismatch')
    d=np.flatnonzero(j['set'].eq('Development')); d=d[np.argsort(j.iloc[d].development_order.to_numpy())]; t=np.flatnonzero(j['set'].eq('Independent Test'))
    if not np.array_equal(j.iloc[d].development_order.to_numpy(),np.arange(len(d))): raise ValueError('Development order mismatch')
    if g is not None and set(g[d])&set(g[t]): raise ValueError('Group leakage')
    return raw,raw[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan),raw.label.to_numpy(int),g,d,t

def stat(y,p,h):
    tn,fp,fn,tp=confusion_matrix(y,h,labels=[0,1]).ravel()
    return dict(Accuracy=accuracy_score(y,h),Precision=precision_score(y,h,zero_division=0),Sensitivity=tp/(tp+fn),Specificity=tn/(tn+fp),F1=f1_score(y,h,zero_division=0),ROC_AUC=roc_auc_score(y,p),MCC=matthews_corrcoef(y,h))

def main():
    if sklearn.__version__!='1.6.1': raise ValueError('Use sklearn 1.6.1')
    data={ds:load(ds) for ds in TOP}; out=BUSI_RUN.parent/('FINAL_HOLDOUT_'+datetime.now().strftime('%Y%m%d_%H%M%S')); out.mkdir()
    rows=[]; preds=[]; features=[]; ci=[]; pairs=[]; plan=[]
    for ds,(raw,X,y,g,d,t) in data.items():
        k,clf=(5,'SVM') if ds=='BUSI' else (10,'LR')
        configs2=list(dict.fromkeys(TOP[ds]+[(m,k,clf) for m in ('proposed','lasso','rfe','mi','mi_rfe','corr_rfe','without_lasso','without_corr','without_mi','without_variance','without_rfe_topk')]+[('shape',None,clf)]))
        plan.extend(dict(dataset=ds,method=m,budget=b,model=c,top5=(m,b,c) in TOP[ds]) for m,b,c in configs2)
    pd.DataFrame(plan).to_csv(out/'frozen_plan.csv',index=False)
    for ds,(raw,X,y,g,d,t) in data.items():
        xd=X.iloc[d].reset_index(drop=True); yd=y[d]; gd=None if g is None else g[d]; inner=cv_splits(xd,yd,gd,3); yt=y[t]; fitted={}; cache={}
        for item in [r for r in plan if r['dataset']==ds]:
            m,b,c=item['method'],item['budget'],item['model']; key=(m,b,c); print(ds,key,flush=True)
            try:
                if (m,b) not in cache: cache[m,b]=fit_comparison(xd,yd,gd,m,b,inner)
                fs,fit=cache[m,b]; model,cvauc=fit[c]; a=fs.transform(X.iloc[t]); p=scores(model,a); h=model.predict(a); fitted[key]=(p,h)
                rows.append(dict(**item,status='OK',Features=len(fs.selected),tuning_AUC=cvauc,**stat(yt,p,h)))
                features.extend(dict(**item,feature=f) for f in fs.selected)
                preds.extend(dict(**item,row=int(r),label=int(v),score=float(z),prediction=int(q),case_id='' if g is None else str(g[r])) for r,v,z,q in zip(t,yt,p,h))
            except Infeasible as e: rows.append(dict(**item,status=str(e)))
        rng=np.random.default_rng(42); groups=np.arange(len(t)) if g is None else g[t]; blocks=[np.flatnonzero(groups==u) for u in np.unique(groups)]; draws=[]
        for _ in range(B):
            ix=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))]);
            if len(np.unique(yt[ix]))==2: draws.append(ix)
        boot={}
        for key,(p,h) in fitted.items():
            vals=pd.DataFrame([stat(yt[ix],p[ix],h[ix]) for ix in draws]); boot[key]=vals.ROC_AUC.to_numpy()
            for metric in vals: ci.append(dict(dataset=ds,method=key[0],budget=key[1],model=key[2],metric=metric,lower=vals[metric].quantile(.025),upper=vals[metric].quantile(.975),replicates=len(draws)))
            fig,ax=plt.subplots(); RocCurveDisplay.from_predictions(yt,p,ax=ax); fig.savefig(out/f'{ds}_{key[0]}_{key[1]}_{key[2]}_ROC.png'); plt.close(fig)
            fig,ax=plt.subplots(); PrecisionRecallDisplay.from_predictions(yt,p,ax=ax); fig.savefig(out/f'{ds}_{key[0]}_{key[1]}_{key[2]}_PR.png'); plt.close(fig)
        k,c=(5,'SVM') if ds=='BUSI' else (10,'LR'); ref=('proposed',k,c); local=[]
        if ref in fitted:
            for key in fitted:
                if key==ref or key[1:]!=(k,c): continue
                delta=roc_auc_score(yt,fitted[key][0])-roc_auc_score(yt,fitted[ref][0]); diff=boot[key]-boot[ref]; pv=(1+np.sum(np.abs(diff-delta)>=abs(delta)))/(len(diff)+1)
                local.append(dict(dataset=ds,reference=str(ref),comparison=str(key),delta_AUC=delta,CI_low=np.quantile(diff,.025),CI_high=np.quantile(diff,.975),p_bootstrap_approx=pv))
        order=sorted(range(len(local)),key=lambda i:local[i]['p_bootstrap_approx']); prev=0
        for rank,i in enumerate(order):
            prev=max(prev,min(1,(len(order)-rank)*local[i]['p_bootstrap_approx'])); local[i]['p_Holm']=prev
        pairs.extend(local)
        for name,records in [('performance',rows),('predictions',preds),('features',features),('confidence_intervals',ci),('paired_comparisons',pairs)]: pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False)
    print('Completed:',out)
if __name__=='__main__': main()
