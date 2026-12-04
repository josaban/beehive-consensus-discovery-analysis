"""Nested LR reference and explicitly cross-fold-informed discovery benchmark."""
from __future__ import annotations
from itertools import combinations
import json
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from features import write_json
from selection import prune

C_GRID=(.1,1.,10.)
THRESHOLDS=np.round(np.arange(.01,.995,.005),3)

def metrics(y,p,threshold=.5):
    y=np.asarray(y,dtype=int); pred=np.asarray(p)>=threshold
    tp=int(((y==0)&~pred).sum()); fn=int(((y==0)&pred).sum())
    fp=int(((y==1)&~pred).sum()); tn=int(((y==1)&pred).sum())
    f0=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
    f1=2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0.
    den=float((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))**.5
    mcc=(tp*tn-fp*fn)/den if den else 0.
    return dict(n=len(y),absent_TP=tp,absent_FN=fn,absent_FP=fp,absent_TN=tn,
                macro_f1=(f0+f1)/2,absent_f1=f0,present_f1=f1,mcc=mcc,
                absent_precision=tp/(tp+fp) if tp+fp else None,
                absent_recall=tp/(tp+fn) if tp+fn else None,
                score=(f0+f1)/2+.25*f0+.1*mcc)

def choose(y,p,groups,thresholds=THRESHOLDS):
    if not np.isfinite(p).all(): raise ValueError('Incomplete inner predictions cannot be silently discarded')
    rows=[]
    for t in thresholds:
        m=metrics(y,p,t)
        minimum=min(metrics(y[groups==g],p[groups==g],t)['score'] for g in np.unique(groups))
        rows.append(dict(threshold=float(t),minimum_inner_score=minimum,pooled_score=m['score'],macro_f1=m['macro_f1']))
    curve=pd.DataFrame(rows).sort_values(['minimum_inner_score','pooled_score','macro_f1','threshold'],
                                        ascending=[False,False,False,True],kind='stable')
    return curve.iloc[0].to_dict(),curve

def fit_predict(x,y,train,test,c,seed):
    if len(np.unique(y[train]))!=2: raise ValueError('Training set lacks a class')
    model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),
                        LogisticRegression(C=c,class_weight='balanced',solver='lbfgs',max_iter=3000,random_state=seed))
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        model.fit(x.loc[train],y[train])
    return model.predict_proba(x.loc[test])[:,1]

def evaluate_outer(exp,outer,atlas=None):
    data=exp.data; cfg=exp.cfg
    branch='discovery_atlas' if atlas is not None else 'nested_selector'
    training=[h for h in data.hives if h!=outer]
    outer_mask=data.fit_mask(training); test=data.groups==outer
    folder=exp.out/branch/f'outer_{outer}'; folder.mkdir(parents=True,exist_ok=True)
    final_features=atlas if atlas is not None else exp.select(training)[0]
    write_json(folder/'outer_features.json',final_features)
    record=dict(branch=branch,outer_test=outer,n_features=len(final_features),pilot=exp.pilot)
    if not final_features: return dict(**record,status='empty_outer_selection'),pd.DataFrame()
    oof={c:np.full(len(data.y),np.nan) for c in C_GRID}; contracts=[]
    for validation in training:
        fit=[h for h in training if h!=validation]
        selected=atlas if atlas is not None else exp.select(fit)[0]
        contracts.append(dict(validation_hive=validation,fit_hives=fit,features=selected,
                              feature_scope='global_discovery' if atlas is not None else 'inner_training_only'))
        if not selected:
            write_json(folder/'inner_contracts.json',contracts)
            return dict(**record,status='empty_inner_selection',failed_validation_hive=validation),pd.DataFrame()
        x=data.selected(selected,fit,hourly=cfg.hourly,temporal=cfg.temporal)
        tr=data.fit_mask(fit); va=data.groups==validation
        for c in C_GRID: oof[c][va]=fit_predict(x,data.y,tr,va,c,cfg.seed)
    write_json(folder/'inner_contracts.json',contracts)
    tuning=[]
    for c in C_GRID:
        best,curve=choose(data.y[outer_mask],oof[c][outer_mask],data.groups[outer_mask])
        tuning.append(dict(C=c,**best))
        curve.to_csv(folder/f'threshold_curve_C{c}.csv',index=False)
    # Historical C objective preserved: pooled score at each C's minimax threshold.
    table=pd.DataFrame(tuning).sort_values(['pooled_score','C'],ascending=[False,True],kind='stable')
    table.to_csv(folder/'tuning.csv',index=False); best=table.iloc[0]
    inner=data.frame.loc[outer_mask,['hive_number','dt','queen_presence']].copy()
    for c in C_GRID: inner[f'prob_present_C{c}']=oof[c][outer_mask]
    inner.to_csv(folder/'inner_predictions.csv',index=False)
    x=data.selected(final_features,training,hourly=cfg.hourly,temporal=cfg.temporal)
    probability=fit_predict(x,data.y,outer_mask,test,float(best.C),cfg.seed)
    m=metrics(data.y[test],probability,float(best.threshold))
    m['absent_average_precision']=float(average_precision_score(1-data.y[test],1-probability))
    prediction=data.frame.loc[test,['hive_number','dt','orig_file','queen_presence']].copy()
    prediction['prob_present']=probability; prediction['y_pred']=(probability>=best.threshold).astype(int)
    prediction['branch']=branch; prediction['threshold']=best.threshold
    prediction.to_csv(folder/'predictions.csv',index=False)
    record=dict(**record,status='ok',C=float(best.C),threshold=float(best.threshold),**m)
    write_json(folder/'metrics.json',record)
    return record,prediction

def build_atlas(exp):
    parts=[]; fit_sets=[]
    for outer in exp.data.hives:
        fit=[h for h in exp.data.hives if h!=outer]; fit_sets.append(fit)
        _,pool=exp.select(fit)
        if pool.empty:
            write_json(exp.out/'atlas_features.json',[]); return []
        pool=pool.copy(); pool['outer']=outer; parts.append(pool)
    long=pd.concat(parts,ignore_index=True)
    a=long.groupby('feature').agg(support=('outer','nunique'),delta_min=('delta_min','min'),
             delta_max=('delta_max','max'),effect_worst=('effect_worst','min'),effect_mean=('effect_worst','mean'),
             hive_worst=('hive_worst','max'),hive_mean=('hive_mean','mean'),margin=('margin','min')).reset_index()
    a=a[(a.support==len(exp.data.hives))&((a.delta_min>0)|(a.delta_max<0))]
    a.to_csv(exp.out/'atlas_preprune.csv',index=False)
    features,drops=prune(exp.data,a,fit_sets,exp.cfg) if len(a) else ([],pd.DataFrame())
    write_json(exp.out/'atlas_features.json',features); drops.to_csv(exp.out/'atlas_pruning_drops.csv',index=False)
    return features

def run(exp,include_atlas=True):
    start=time.perf_counter(); records=[]; predictions=[]
    for outer in exp.data.hives:
        print('Nested outer test hive',outer,flush=True)
        row,pred=evaluate_outer(exp,outer); records.append(row)
        if len(pred): predictions.append(pred)
        pd.DataFrame(records).to_csv(exp.out/'per_fold_metrics.csv',index=False)
    if include_atlas:
        atlas=build_atlas(exp)
        for outer in exp.data.hives:
            print('Descriptive atlas outer test hive',outer,flush=True)
            row,pred=evaluate_outer(exp,outer,atlas); records.append(row)
            if len(pred): predictions.append(pred)
            pd.DataFrame(records).to_csv(exp.out/'per_fold_metrics.csv',index=False)
    if predictions: pd.concat(predictions,ignore_index=True).to_csv(exp.out/'predictions.csv',index=False)
    summary=dict(pilot=exp.pilot,seconds=time.perf_counter()-start,signature=exp.signature,
                 interpretation='Within-cohort nested selector; atlas is cross-fold-informed discovery, gap is descriptive',
                 historical_K=exp.cfg.k,branches={})
    for branch in sorted(set(r['branch'] for r in records)):
        subset=[r for r in records if r['branch']==branch]
        complete=len(subset)==len(exp.data.hives) and all(r['status']=='ok' for r in subset)
        summary['branches'][branch]=dict(complete=complete,successful_folds=sum(r['status']=='ok' for r in subset),
            **{metric:float(np.mean([r[metric] for r in subset])) if complete else None
               for metric in ['macro_f1','absent_f1','absent_average_precision']})
    b=summary['branches']; a=b.get('discovery_atlas',{}).get('macro_f1'); n=b['nested_selector']['macro_f1']
    summary['descriptive_gap']=a-n if a is not None and n is not None else None
    summary['status']='complete' if all(bi['complete'] for bi in b.values()) else 'completed_with_undefined_models'
    write_json(exp.out/'summary.json',summary)
    return summary
