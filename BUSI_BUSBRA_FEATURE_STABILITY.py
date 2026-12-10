# -*- coding: utf-8 -*-
"""Development-only feature selection stability; reuses frozen holdout selector."""
from pathlib import Path
from datetime import datetime
from itertools import combinations
from collections import Counter
import numpy as np
import pandas as pd
import BUSI_BUSBRA_FINAL_HOLDOUT as h


def main():
    if h.sklearn.__version__ != '1.6.1':
        raise RuntimeError('Use scikit-learn 1.6.1')
    out = h.BUSI_RUN.parent / ('FEATURE_STABILITY_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    freq, audit, selected, summary, pairs = [], [], [], [], []
    for ds, budget in [('BUSI', 5), ('BUS-BRA', 10)]:
        raw, X, y, g, d, t = h.load(ds)
        xd = X.iloc[d].reset_index(drop=True)
        yd = y[d]
        gd = None if g is None else g[d]
        for k in (3, 5, 10):
            sets = []
            for i, (tr, va) in enumerate(h.cv_splits(xd, yd, gd, k), 1):
                print(ds, k, 'fold', i, flush=True)
                rec = dict(dataset=ds, budget=budget, folds=k, fold=i, train_n=len(tr), validation_n=len(va))
                try:
                    fs = h.ControlledSelector(h.METHODS['proposed'], budget).fit(xd.iloc[tr], yd[tr])
                    s = set(fs.selected)
                    if len(s) != budget: raise RuntimeError('Budget mismatch')
                    sets.append((i,s))
                    selected.extend(dict(**rec, feature=f) for f in sorted(s))
                    audit.append(dict(**rec, status='OK', **fs.audit))
                except h.Infeasible as e:
                    audit.append(dict(**rec, status=str(e)))
            counts = Counter(f for _, s in sets for f in s)
            n = len(sets)
            for f in xd.columns:
                freq.append(dict(dataset=ds,budget=budget,folds=k,feature=f,selected_count=counts[f],successful_folds=n,planned_folds=k,frequency_pct=100*counts[f]/n if n else np.nan))
            vals=[]
            for (i,a),(j,b) in combinations(sets,2):
                v=len(a&b)/len(a|b); vals.append(v)
                pairs.append(dict(dataset=ds,budget=budget,folds=k,fold_a=i,fold_b=j,jaccard=v))
            summary.append(dict(dataset=ds,budget=budget,folds=k,successful_folds=n,planned_folds=k,unique_features=len(counts),pair_count=len(vals),jaccard_mean=np.mean(vals) if vals else np.nan,jaccard_sd=np.std(vals,ddof=1) if len(vals)>1 else np.nan))
            for name, rows in [('frequency_long',freq),('fold_audit',audit),('selected_features',selected),('jaccard_summary',summary),('jaccard_pairs',pairs)]:
                pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    f=pd.DataFrame(freq)
    keep=f.groupby(['dataset','budget','feature']).selected_count.transform('sum')>0
    wide=f[keep].pivot(index=['dataset','budget','feature'],columns='folds',values='frequency_pct').reset_index().rename(columns={3:'3-fold (%)',5:'5-fold (%)',10:'10-fold (%)'})
    wide['mean_frequency_pct']=wide[['3-fold (%)','5-fold (%)','10-fold (%)']].mean(axis=1)
    wide.sort_values(['dataset','mean_frequency_pct','feature'],ascending=[True,False,True]).to_csv(out/'stability_table.csv',index=False)
    print('Completed:',out)

if __name__=='__main__':
    main()
