#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""BUSI integrated, development-only feature selection and nested CV.
Run directly in Jupyter or Python. Requires PyRadiomics, SimpleITK, Pillow, numpy, pandas, scikit-learn, openpyxl, matplotlib.
"""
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

def main():
    from datetime import datetime
    if sklearn.__version__ != '1.6.1': raise RuntimeError('Use sklearn 1.6.1 to match BUSI')
    if FINAL_TEST: raise ValueError('Holdout evaluation disabled in this protocol')
    raw=pd.read_excel(RAW_FILE,dtype={'image_id':str,'case_id':str})
    split=pd.read_csv(SPLIT_FILE,dtype={'image_id':str,'case_id':str})
    keys=['image_id','case_id','label']
    for frame in (raw,split):
        if frame[keys].isna().any().any() or frame.image_id.duplicated().any(): raise ValueError('Invalid metadata')
        if frame.case_id.str.strip().eq('').any() or frame.image_id.str.strip().eq('').any(): raise ValueError('Blank ID')
        if not frame.label.isin([0,1]).all(): raise ValueError('Invalid label')
    if set(raw.image_id)!=set(split.image_id): raise ValueError('Raw/split image mismatch')
    joined=raw.merge(split[keys+['set']],on='image_id',validate='one_to_one',suffixes=('','_split'),sort=False)
    if not joined.case_id.eq(joined.case_id_split).all() or not joined.label.eq(joined.label_split).all(): raise ValueError('Case/label mismatch')
    if not joined['set'].isin(['Development','Independent Test']).all(): raise ValueError('Unknown split role')
    cols=[c for c in raw if c.startswith(('original_','wavelet-','log-'))]
    if len(cols)!=753: raise ValueError(f'Expected 753 features, found {len(cols)}')
    X=raw[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan); y=raw.label.to_numpy(dtype=int); g=raw.case_id.to_numpy()
    dev=np.flatnonzero(joined['set'].eq('Development')); test=np.flatnonzero(joined['set'].eq('Independent Test'))
    if set(g[dev]) & set(g[test]): raise ValueError('Case leakage in saved split')
    if any(len(np.unique(y[i]))!=2 for i in (dev,test)): raise ValueError('Split lacks class')
    xd=X.iloc[dev].reset_index(drop=True); yd=y[dev]; gd=g[dev]
    for cv in FOLDS:
        for tr,va in cv_splits(xd,yd,gd,cv):
            if cv in PERFORMANCE_FOLDS: cv_splits(xd.iloc[tr],yd[tr],gd[tr],INNER_FOLDS)
    run=OUTPUT_DIR/('BUS_BRA_run_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); run.mkdir(parents=True,exist_ok=False)
    manifest=joined[keys+['set']].copy(); manifest['row']=np.arange(len(raw)); manifest.loc[dev,'development_order']=np.arange(len(dev)); manifest.to_csv(run/'split.csv',index=False)
    print('Output:',run,flush=True)
    print('Development/test images:',len(dev),len(test),'cases:',len(set(g[dev])),len(set(g[test])),flush=True)
    # All methods use the same outer and inner partitions.
    audit=[]; results=[]; predictions=[]; features=[]; membership=[]; inner_membership=[]
    for cv in FOLDS:
        for fold,(tr,va) in enumerate(cv_splits(xd,yd,gd,cv),1):
            print(f'Outer {cv}/{fold}',flush=True)
            for role,ix in [('train',tr),('validation',va)]:
                membership.extend(dict(cv=cv,fold=fold,role=role,row=int(dev[i]),case_id=str(g[dev[i]])) for i in ix)
            for method,stages,k in [('corr',('corr',),None),('mi',('mi',),None),('lasso',('lasso',),None),('sequential',PROPOSED[:-1],None),('full5',PROPOSED,5),('full10',PROPOSED,10)]:
                fs=ControlledSelector(stages,k); status='OK'
                try: fs.fit(xd.iloc[tr],yd[tr])
                except Infeasible as e: status=str(e)
                audit.append(dict(cv=cv,fold=fold,method=method,status=status,**fs.audit))
            if cv not in PERFORMANCE_FOLDS: continue
            xtr=xd.iloc[tr]; ytr=yd[tr]; gg=None if gd is None else gd[tr]; inner=cv_splits(xtr,ytr,gg,INNER_FOLDS)
            for j,(it,iv) in enumerate(inner,1):
                for role,ix in [('train',it),('validation',iv)]: inner_membership.extend(dict(cv=cv,fold=fold,inner=j,role=role,row=int(dev[tr[i]]),case_id=str(g[dev[tr[i]]])) for i in ix)
            for method,k in configs():
                start=perf_counter(); base=dict(cv=cv,fold=fold,method=method,budget=k or 0)
                print(' ',method,k,flush=True)
                try: fs,fit=fit_comparison(xtr,ytr,gg,method,k,inner)
                except Infeasible as e:
                    results.extend(dict(**base,classifier=c,status=str(e)) for c in models()); continue
                a=fs.transform(xtr); b=fs.transform(xd.iloc[va]); elapsed=perf_counter()-start
                features.extend(dict(**base,feature=f) for f in fs.selected)
                for name,(m,inner_auc) in fit.items():
                    met=evaluate(m,b,yd[va]); train=evaluate(m,a,ytr)
                    results.append(dict(**base,classifier=name,status='OK',selected=len(fs.idx),inner_AUC=inner_auc,train_AUC=train['AUC'],AUC_gap=train['AUC']-met['AUC'],shared_fit_seconds=elapsed,params=str(m.get_params()),**met))
                    predictions.extend(dict(**base,classifier=name,row=int(dev[i]),case_id=str(g[dev[i]]),label=int(yd[i]),score=float(p),prediction=int(q)) for i,p,q in zip(va,scores(m,b),m.predict(b)))
                pd.DataFrame(results).to_csv(run/'performance_checkpoint.csv',index=False)
            pd.DataFrame(audit).to_csv(run/'feature_audit.csv',index=False)
    r=pd.DataFrame(results); a=pd.DataFrame(audit); f=pd.DataFrame(features); o=pd.DataFrame(predictions)
    keys=['cv','method','budget','classifier']; summary=r.groupby(keys).agg(attempted=('status','size'),successful=('status',lambda x:sum(x=='OK'))).reset_index()
    good=r[r.status=='OK']; metric_cols=['AUC','AP','F1','MCC','Sensitivity','Specificity','Accuracy','BalancedAccuracy','AUC_gap','selected','shared_fit_seconds']
    if not good.empty:
        stats=good.groupby(keys)[metric_cols].agg(['mean','std']); stats.columns=['_'.join(c) for c in stats.columns]; summary=summary.merge(stats.reset_index(),on=keys,how='left')
    summary['complete']=summary.successful==summary.attempted
    # Paired outer-fold differences are descriptive, not independent inferential tests.
    diffs=[]
    for (cv,k,clf),z in good.groupby(['cv','budget','classifier']):
        ref=z[z.method=='proposed'].set_index('fold')
        for method in sorted(set(z.method)-{'proposed'}):
            alt=z[z.method==method].set_index('fold'); ix=ref.index.intersection(alt.index)
            if len(ix): diffs.append(dict(cv=cv,budget=k,classifier=clf,method=method,paired_folds=len(ix),delta_AUC_mean=(ref.loc[ix,'AUC']-alt.loc[ix,'AUC']).mean(),complete=len(ix)==cv))
    stab=[]
    if not f.empty:
        for (cv,method,k),z in f.groupby(['cv','method','budget']):
            sets=[set(v.feature) for _,v in z.groupby('fold')]; js=[len(x&y)/len(x|y) for x,y in combinations(sets,2)]; stab.append(dict(cv=cv,method=method,budget=k,successful_folds=len(sets),Jaccard_mean=np.mean(js) if js else np.nan))
    counts=a.groupby(['cv','method'])[[c for c in ['input','variance','corr','mi','lasso','rfe','selected'] if c in a]].agg(['mean','std']); counts.columns=['_'.join(c) for c in counts.columns]
    sheets={'Feature_counts':counts.reset_index(),'Feature_audit':a,'Performance':r,'Summary':summary,'Matched_differences':pd.DataFrame(diffs),'Stability':pd.DataFrame(stab),'Selected_features':f,'OOF':o,'Outer_membership':pd.DataFrame(membership),'Inner_membership':pd.DataFrame(inner_membership)}
    sheets['Dataset']=manifest.groupby(['set','label']).agg(images=('image_id','size'),cases=('case_id','nunique')).reset_index()
    with pd.ExcelWriter(run/'BUS_BRA_reviewer_results.xlsx') as w:
        for name,df in sheets.items(): df.to_excel(w,sheet_name=name,index=False)
    (run/'protocol.json').write_text(json.dumps(dict(seed=SEED,raw_sha256=hashlib.sha256(RAW_FILE.read_bytes()).hexdigest(),split_sha256=hashlib.sha256(SPLIT_FILE.read_bytes()).hexdigest(),python=sys.version,sklearn=sklearn.__version__,methods=METHODS,configs=list(configs()),budgets=BUDGETS,performance_folds=PERFORMANCE_FOLDS,inner=INNER_FOLDS,holdout_evaluated=False,patient_groups=True,group_column='case_id',rfe_step=RFE_STEP,lasso_C=LASSO_C,metrics_unit='image',duplicate_audit='not independently verified'),indent=2),encoding='utf-8')
    print('Completed:',run,flush=True)
if __name__=='__main__': main()
