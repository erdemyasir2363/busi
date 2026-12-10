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

# Jupyter settings: edit only this block.
BASE_DIR = Path(r"C:\Users\bahad\OneDrive\Masaüstü\AKADEMİK\AKADEMİK FAALİYETLER\DERGİ ÇALIŞMALARI\Diagnostic\BUSI\Dataset_BUSI_with_GT")
OUTPUT_DIR = Path(r"C:\Users\bahad\OneDrive\Masaüstü\AKADEMİK\AKADEMİK FAALİYETLER\DERGİ ÇALIŞMALARI\Diagnostic\05.12.2026_busi")
FINAL_TEST = False
INNER_FOLDS = 3
PATIENT_CSV = None  # optional CSV: class_name,image_name,patient_id
EXISTING_SPLIT = None  # optional prior split manifest

def extract_raw(out):
    from PIL import Image
    import SimpleITK as sitk
    from radiomics import featureextractor
    from collections import defaultdict
    import logging
    logging.getLogger('radiomics').setLevel(logging.ERROR)
    groups=defaultdict(list); audit=[]; rows=[]
    for cls,label in [('benign',0),('malignant',1)]:
        folder=BASE_DIR/cls
        if not folder.is_dir(): raise FileNotFoundError(folder)
        for path in sorted(folder.iterdir(),key=lambda p:p.name.casefold()):
            if path.suffix.lower() not in ('.png','.jpg','.jpeg') or '_mask' in path.stem.lower(): continue
            rec=dict(class_name=cls,image_name=path.name,label=label)
            try:
                with Image.open(path) as im: a=np.asarray(im.convert('L'))
                digest=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
                masks=[m for m in folder.iterdir() if m.suffix.lower() in ('.png','.jpg','.jpeg') and (m.stem.casefold()==path.stem.casefold()+'_mask' or m.stem.casefold().startswith(path.stem.casefold()+'_mask_'))]
                masks.sort(key=lambda m:(m.stem.casefold()!=path.stem.casefold()+'_mask',m.name.casefold()))
                groups[digest].append((rec,path,masks))
            except Exception as e: audit.append(dict(**rec,status='read_error',reason=str(e)))
    extractor=featureextractor.RadiomicsFeatureExtractor()
    extractor.enableAllFeatures(); extractor.enableImageTypes(Original={},Wavelet={},LoG={'sigma':[1.,2.,3.]})
    for i,(digest,items) in enumerate(sorted(groups.items()),1):
        conflict=len({r['label'] for r,_,_ in items})>1; kept=False
        for rec,path,masks in items:
            row=dict(**rec,pixel_sha256=digest,mask_count=len(masks))
            try:
                if conflict: raise ValueError('conflicting_duplicate_labels')
                if kept: raise ValueError('same_label_duplicate')
                if not masks: raise ValueError('missing_mask')
                # Preserve original first-mask policy; record multiple masks.
                with Image.open(path) as im: a=np.asarray(im.convert('L'),dtype=np.float32)
                with Image.open(masks[0]) as im: b=(np.asarray(im.convert('L'))>0).astype(np.uint8)
                if a.shape!=b.shape or not b.any(): raise ValueError('invalid_mask')
                result=extractor.execute(sitk.GetImageFromArray(a),sitk.GetImageFromArray(b))
                feats={k:float(v) for k,v in result.items() if k.startswith(('original_','wavelet-','log-'))}
                rows.append(dict(**rec,**feats)); kept=True
                audit.append(dict(**row,status='kept',mask=masks[0].name))
            except Exception as e: audit.append(dict(**row,status='excluded',reason=str(e)))
        if i%25==0: print(f'Extraction {i}/{len(groups)}',flush=True)
    pd.DataFrame(audit).to_csv(out/'extraction_audit.csv',index=False,encoding='utf-8-sig')
    raw=pd.DataFrame(rows)
    if raw.empty: raise RuntimeError('No extracted features; inspect extraction_audit.csv')
    if PATIENT_CSV is not None:
        ids=pd.read_csv(PATIENT_CSV,dtype=str)
        raw=raw.merge(ids[['class_name','image_name','patient_id']],on=['class_name','image_name'],how='left',validate='one_to_one')
        if raw.patient_id.isna().any(): raise ValueError('Missing patient IDs')
    path=out/'01_raw_radiomics_features.xlsx'; raw.to_excel(path,index=False)
    return path

# Controlled reviewer experiments. All selection is fitted on training partitions only.
from itertools import combinations
from time import perf_counter
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_curve
from scipy.stats import binomtest

RAW_FILE = None  # optionally reuse an audited raw workbook from this extraction protocol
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

def holm(p):
    p=np.asarray(p); order=np.argsort(p); out=np.empty(len(p)); out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p))))); return out

def paired_holdout(pred,g):
    # Only on holdout, not pooled cross-validation predictions. Cluster bootstrap if IDs exist.
    rows=[]; rng=np.random.default_rng(SEED)
    for (clf,k),z in pred.groupby(['classifier','budget']):
        ref=z[z.method=='proposed'].set_index('row')
        if ref.empty: continue
        for method in sorted(set(z.method)-{'proposed'}):
            alt=z[z.method==method].set_index('row'); ids=ref.index
            if set(ids)!=set(alt.index): continue
            alt=alt.loc[ids]; y=ref.label.to_numpy(); a=ref.score.to_numpy(); b=alt.score.to_numpy(); d=roc_auc_score(y,a)-roc_auc_score(y,b)
            if g is None: units=[np.array([i]) for i in range(len(y))]
            else:
                gg=g[ids.to_numpy(dtype=int)]; units=[np.flatnonzero(gg==v) for v in np.unique(gg)]
            boot=[]
            for _ in range(BOOTSTRAPS):
                ix=np.concatenate([units[i] for i in rng.integers(len(units),size=len(units))]); yy=y[ix]
                if len(np.unique(yy))==2: boot.append(roc_auc_score(yy,a[ix])-roc_auc_score(yy,b[ix]))
            lo,hi=np.quantile(boot,[.025,.975]) if boot else (np.nan,np.nan)
            ac=ref.prediction.to_numpy()==y; bc=alt.prediction.to_numpy()==y; n10=int(sum(ac&~bc)); n01=int(sum(~ac&bc))
            p=binomtest(n10,n10+n01,.5).pvalue if n10+n01 else 1.
            rows.append(dict(classifier=clf,budget=k,reference='proposed',method=method,delta_AUC=d,CI95_low=lo,CI95_high=hi,bootstrap_valid=len(boot),McNemar_p=p if g is None else np.nan))
    out=pd.DataFrame(rows)
    if not out.empty and out.McNemar_p.notna().any(): out['McNemar_Holm']=holm(out.McNemar_p.to_numpy())
    return out



# Supplementary analysis: use the exact original run folder.
# Set SOURCE_RUN explicitly if more than one matching folder exists.
SOURCE_RUN = None
METHODS.update(shape_rfe=('shape','rfe'), nonshape=('nonshape',),
               nonshape_rfe=('nonshape','rfe'), corr_rfe=('corr','rfe'),
               without_rfe_topk=PROPOSED[:-1],
               shape_plus_nonshape=('shape','rfe'))
# The last method is not used: no mixed-budget rule is defined.
METHODS.pop('shape_plus_nonshape')

def supplementary_configs():
    return [('shape',None),('nonshape',None),('shape_rfe',5)] + [(m,k) for k in (5,10) for m in ('nonshape_rfe','corr_rfe','without_rfe_topk','proposed')]

def main():
    from datetime import datetime
    required=['01_raw_radiomics_features.xlsx','split.csv','protocol.json','BUSI_reviewer_results.xlsx']
    candidates=[d for d in OUTPUT_DIR.glob('BUSI_run_*') if all((d/f).is_file() for f in required)]
    if SOURCE_RUN is None:
        if len(candidates)!=1: raise ValueError('Set SOURCE_RUN to the exact previous run folder: '+str(candidates))
        src=candidates[0]
    else: src=Path(SOURCE_RUN)
    proto=json.loads((src/'protocol.json').read_text(encoding='utf-8'))
    raw_path=src/required[0]
    digest=hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if digest!=proto['raw_sha256']: raise ValueError('Raw workbook hash mismatch')
    if proto['patient_groups'] or proto['holdout_evaluated'] or proto['performance_folds']!=[5] or proto['inner']!=3 or proto['seed']!=SEED or proto['rfe_step']!=RFE_STEP or proto['lasso_C']!=LASSO_C: raise ValueError('Original protocol differs from expected BUSI run')
    if sklearn.__version__!=proto['sklearn']: raise ValueError('Use original sklearn version '+proto['sklearn'])
    raw=pd.read_excel(raw_path); split=pd.read_csv(src/'split.csv'); keys=['class_name','image_name']
    joined=raw[keys].merge(split,on=keys,how='left',validate='one_to_one')
    if len(split)!=len(raw) or not joined['set'].isin(['Development','Independent Test']).all(): raise ValueError('Split mismatch')
    dev=np.flatnonzero(joined['set'].eq('Development')); dev=dev[np.argsort(joined.iloc[dev].development_order.to_numpy())]
    if not np.array_equal(joined.iloc[dev].development_order.to_numpy(),np.arange(len(dev))): raise ValueError('Invalid development order')
    cols=[c for c in raw if c.startswith(('original_','wavelet-','log-'))]
    if len(cols)!=753 or not raw.class_name.map({'benign':0,'malignant':1}).eq(raw.label).all(): raise ValueError('Invalid features or labels')
    X=raw.iloc[dev][cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).reset_index(drop=True); y=raw.label.to_numpy(dtype=int)[dev]
    old=src/required[3]; outer=pd.read_excel(old,sheet_name='Outer_membership'); inn=pd.read_excel(old,sheet_name='Inner_membership')
    folds=cv_splits(X,y,None,5); plans=[]
    for fold,(tr,va) in enumerate(folds,1):
        for role,ix in [('train',tr),('validation',va)]:
            expected=outer[(outer.cv==5)&(outer.fold==fold)&(outer.role==role)].row.to_numpy()
            if not np.array_equal(expected,dev[ix]): raise ValueError('Outer membership mismatch')
        inner=cv_splits(X.iloc[tr],y[tr],None,3)
        for j,(it,iv) in enumerate(inner,1):
            for role,ix in [('train',it),('validation',iv)]:
                expected=inn[(inn.cv==5)&(inn.fold==fold)&(inn.inner==j)&(inn.role==role)].row.to_numpy()
                if not np.array_equal(expected,dev[tr[ix]]): raise ValueError('Inner membership mismatch')
        plans.append((fold,tr,va,inner))
    run=OUTPUT_DIR/('BUSI_supplementary_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); run.mkdir(parents=True)
    print('Output:',run,flush=True)
    results=[]; predictions=[]; features=[]; audit=[]
    for fold,tr,va,inner in plans:
        for method,k in supplementary_configs():
            base=dict(cv=5,fold=fold,method=method,budget=k or 0); print(fold,method,k,flush=True); start=perf_counter()
            try: fs,fit=fit_comparison(X.iloc[tr],y[tr],None,method,k,inner)
            except Infeasible as e:
                results.extend(dict(**base,classifier=c,status=str(e)) for c in models())
            else:
                a=fs.transform(X.iloc[tr]); b=fs.transform(X.iloc[va]); elapsed=perf_counter()-start
                audit.append(dict(**base,**fs.audit)); features.extend(dict(**base,feature=f) for f in fs.selected)
                for name,(m,ia) in fit.items():
                    met=evaluate(m,b,y[va]); train=evaluate(m,a,y[tr]); results.append(dict(**base,classifier=name,status='OK',selected=len(fs.idx),inner_AUC=ia,train_AUC=train['AUC'],AUC_gap=train['AUC']-met['AUC'],shared_fit_seconds=elapsed,params=str(m.get_params()),**met))
                    predictions.extend(dict(**base,classifier=name,row=int(dev[i]),label=int(y[i]),score=float(p),prediction=int(q)) for i,p,q in zip(va,scores(m,b),m.predict(b)))
            pd.DataFrame(results).to_csv(run/'performance_checkpoint.csv',index=False)
    r=pd.DataFrame(results); f=pd.DataFrame(features); o=pd.DataFrame(predictions); good=r[r.status=='OK']; keys=['method','budget','classifier']
    summary=r.groupby(keys).agg(attempted=('status','size'),successful=('status',lambda x:sum(x=='OK'))).reset_index(); summary['complete']=summary.successful==5
    stats=good.groupby(keys)[['AUC','AP','F1','MCC','Sensitivity','Specificity','Accuracy','BalancedAccuracy','AUC_gap','selected']].agg(['mean','std']); stats.columns=['_'.join(c) for c in stats.columns]; summary=summary.merge(stats.reset_index(),on=keys,how='left')
    previous=pd.read_excel(old,sheet_name='Performance'); compare_keys=['cv','fold','method','budget','classifier']; replay=r[r.method.isin(['shape','proposed'])].merge(previous,on=compare_keys,suffixes=('_new','_old'),validate='one_to_one'); replay['AUC_difference']=replay.AUC_new-replay.AUC_old; replay['status_match']=(replay.status_new.eq('OK')==replay.status_old.eq('OK'))
    diffs=[]
    for (k,c),z in good.groupby(['budget','classifier']):
        ref=z[z.method=='proposed'].set_index('fold')
        for method in sorted(set(z.method)-{'proposed'}):
            alt=z[z.method==method].set_index('fold'); ix=ref.index.intersection(alt.index)
            if len(ix): diffs.append(dict(budget=k,classifier=c,method=method,paired_folds=len(ix),complete=len(ix)==5,delta_AUC_mean=(ref.loc[ix,'AUC']-alt.loc[ix,'AUC']).mean()))
    stab=[]
    for (m,k),z in f.groupby(['method','budget']):
        sets=[set(v.feature) for _,v in z.groupby('fold')]; js=[len(a&b)/len(a|b) for a,b in combinations(sets,2)]; stab.append(dict(method=m,budget=k,successful_folds=len(sets),Jaccard_mean=np.mean(js) if js else np.nan))
    with pd.ExcelWriter(run/'BUSI_supplementary_results.xlsx') as w:
        for name,df in dict(Performance=r,Summary=summary,Matched_differences=pd.DataFrame(diffs),Stability=pd.DataFrame(stab),Selected_features=f,OOF=o,Feature_audit=pd.DataFrame(audit),Reference_replay=replay,Outer_membership=outer,Inner_membership=inn).items(): df.to_excel(w,sheet_name=name,index=False)
    (run/'protocol.json').write_text(json.dumps(dict(source=str(src),raw_sha256=digest,split_sha256=hashlib.sha256((src/'split.csv').read_bytes()).hexdigest(),sklearn=sklearn.__version__,configs=supplementary_configs(),exploratory=True,holdout_evaluated=False,patient_groups=False,seed=SEED),indent=2),encoding='utf-8')
    print('Completed:',run,flush=True)

if __name__=='__main__': main()
