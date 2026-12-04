"""Fit-set-local pairwise screening, full-family BH and train-only pruning."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from itertools import combinations
from importlib.metadata import version
import json
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from features import path, write_json, digest, VERSION, INDICATOR

@dataclass(frozen=True)
class Config:
    class_delta: float = .474
    hive_delta: float = .147
    q_max: float = .05
    correlation: float = .90
    k: int = 13  # Historical fixed cap; never changed to match the newly observed atlas.
    block_parents: int = 48
    hourly: bool = True
    temporal: bool = True
    indicators: bool = True
    enforce_hive: bool = True
    pruning: bool = True
    seed: int = 42

def bh(p):
    p=np.asarray(p,dtype=float); q=np.full(len(p),np.nan); finite=np.isfinite(p)
    v=p[finite]; order=np.argsort(v,kind='stable')
    ranked=v[order]*len(v)/np.arange(1,len(v)+1)
    adjusted=np.minimum.accumulate(ranked[::-1])[::-1].clip(0,1)
    out=np.empty(len(v)); out[order]=adjusted; q[finite]=out
    return q

def screen_pair(x, groups, labels, pair):
    mask=np.isin(groups,pair); a=x.to_numpy(dtype=float)[mask]
    y=labels[mask]; g=groups[mask]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        count=np.isfinite(a).sum(0); variance=np.nanvar(a,axis=0)
    n1=np.isfinite(a[y==1]).sum(0); n0=np.isfinite(a[y==0]).sum(0)
    na=np.isfinite(a[g==pair[0]]).sum(0); nb=np.isfinite(a[g==pair[1]]).sum(0)
    valid=(count>=8)&(count>=.8*len(a))&(variance>1e-10)&(n1>=4)&(n0>=4)&(na>=4)&(nb>=4)
    p=np.full(x.shape[1],np.nan); delta=p.copy(); hive=p.copy()
    if valid.any():
        r=mannwhitneyu(a[y==1][:,valid],a[y==0][:,valid],axis=0,alternative='two-sided',method='auto',nan_policy='omit')
        p[valid]=r.pvalue; delta[valid]=2*r.statistic/(n1[valid]*n0[valid])-1
        r=mannwhitneyu(a[g==pair[1]][:,valid],a[g==pair[0]][:,valid],axis=0,alternative='two-sided',method='auto',nan_policy='omit')
        hive[valid]=np.abs(2*r.statistic/(na[valid]*nb[valid])-1)
    return pd.DataFrame(dict(feature=x.columns,p=p,delta=delta,hive=hive,pair=f'{pair[0]}-{pair[1]}'))

def aggregate(raw, n_pairs, cfg):
    raw=raw.copy(); raw['q']=np.nan
    # Once per entire pair-specific eligible family, AFTER joining all blocks.
    for _,ix in raw.groupby('pair').groups.items(): raw.loc[ix,'q']=bh(raw.loc[ix,'p'])
    raw['abs_delta']=raw.delta.abs()
    raw['pass']=(raw.q<=cfg.q_max)&(raw.abs_delta>=cfg.class_delta)
    if cfg.enforce_hive: raw['pass'] &= raw.hive<=cfg.hive_delta
    a=raw.groupby('feature',sort=False).agg(
        pair_count=('pair','nunique'),passes=('pass','sum'),delta_min=('delta','min'),
        delta_max=('delta','max'),effect_worst=('abs_delta','min'),effect_mean=('abs_delta','mean'),
        hive_worst=('hive','max'),hive_mean=('hive','mean'),q_max=('q','max')).reset_index()
    a['strict_pass']=(a.pair_count==n_pairs)&(a.passes==n_pairs)&((a.delta_min>0)|(a.delta_max<0))
    a['margin']=a.effect_worst-a.hive_worst-a.hive_mean
    counts=raw.groupby('pair').agg(candidate_count=('feature','size'),eligible_tests=('p','count')).reset_index()
    return a,counts

RANK=['effect_worst','effect_mean','hive_worst','hive_mean','margin','feature']

def ranked(candidates,cfg):
    c=candidates.copy()
    if not cfg.enforce_hive: c['hive_worst']=0.; c['hive_mean']=0.; c['margin']=0.
    return c.sort_values(RANK,ascending=[False,False,True,True,False,True],kind='stable')

def prune(data,candidates,fit_sets,cfg,cap=None):
    """Median training-set correlations for atlas; a single fit set for selector."""
    names=ranked(candidates,cfg).feature.tolist(); kept=[]; drops=[]
    if not cfg.pruning: return names[:cap] if cap is not None else names,pd.DataFrame()
    kept_z={tuple(s):np.empty((data.fit_mask(s).sum(),0)) for s in fit_sets}
    for start in range(0,len(names),32):
        batch=names[start:start+32]; zs={}
        for fit in fit_sets:
            x=data.selected(batch,fit,hourly=cfg.hourly,temporal=cfg.temporal).loc[data.fit_mask(fit)]
            x=x.fillna(x.median()); r=x.rank().to_numpy(dtype=float)
            z=r-np.nanmean(r,axis=0); norm=np.sqrt(np.nansum(z*z,axis=0))
            zs[tuple(fit)]=np.divide(z,norm,out=np.zeros_like(z),where=norm>0)
        for j,name in enumerate(batch):
            hit=[]
            if kept:
                cor=np.median(np.vstack([np.abs(zs[tuple(s)][:,j]@kept_z[tuple(s)]) for s in fit_sets]),axis=0)
                hit=np.flatnonzero(cor>=cfg.correlation)
            if len(hit): drops.append(dict(feature=name,dropped_due_to=kept[int(hit[0])],correlation=float(cor[hit[0]])))
            else:
                kept.append(name)
                for s in fit_sets: kept_z[tuple(s)]=np.column_stack([kept_z[tuple(s)],zs[tuple(s)][:,j]])
                if cap is not None and len(kept)>=cap: return kept,pd.DataFrame(drops)
    return kept,pd.DataFrame(drops)

class Experiment:
    def __init__(self,data,out,cfg=Config(),pilot_parents=None):
        self.data=data; self.out=path(out); self.cfg=cfg; self.out.mkdir(parents=True,exist_ok=True)
        pool=data.parents if cfg.indicators else [p for p in data.parents if not INDICATOR.search(p)]
        if pilot_parents is not None:
            ix=np.linspace(0,len(pool)-1,min(pilot_parents,len(pool))).astype(int)
            pool=[pool[i] for i in ix]
        self.pool=pool; self.pilot=pilot_parents is not None
        code=b''.join((path(__file__).parent/f).read_bytes() for f in ['features.py','selection.py','evaluation.py'])
        meta=dict(version=VERSION,source_hash=data.source_hash,code_hash=digest(code),
                  config=asdict(cfg),pool=pool,pilot=self.pilot,
                  environment={p:version(p) for p in ['numpy','pandas','scipy','scikit-learn','pyarrow']})
        signature=digest(json.dumps(meta,sort_keys=True).encode()); self.signature=signature
        manifest=self.out/'manifest.json'
        if manifest.exists() and json.loads(manifest.read_text())['signature']!=signature:
            raise ValueError('Different code, data, settings or environment: choose a NEW results directory')
        write_json(manifest,dict(signature=signature,**meta))
        pd.DataFrame({'excluded_parent':data.excluded}).to_csv(self.out/'structural_exclusions.csv',index=False)
        data.temporal_audit().to_csv(self.out/'time_and_lag_audit.csv',index=False)

    def select(self,fit_hives):
        fit=tuple(sorted(fit_hives)); self.data.fit_mask(fit)
        folder=self.out/('fit_'+'_'.join(map(str,fit))); folder.mkdir(exist_ok=True)
        finished=folder/'selection.json'
        if finished.exists():
            info=json.loads(finished.read_text()); return info['features'],pd.read_csv(folder/'strict_pool.csv')
        parents=self.data.eligible_parents(fit,self.pool)
        write_json(folder/'fit_contract.json',dict(fit_hives=fit,labels_accessed_from=fit,
                   pair_screening=list(combinations(fit,2)),parents_after_base_gate=len(parents)))
        write_json(folder/'eligible_parents.json',parents)
        pairs=list(combinations(fit,2)); blocks=[]; begin=time.perf_counter()
        for b,start in enumerate(range(0,len(parents),self.cfg.block_parents)):
            file=folder/f'block_{b:05d}.csv.gz'
            if file.exists(): raw=pd.read_csv(file)
            else:
                x=self.data.generate(parents[start:start+self.cfg.block_parents],fit,
                                     hourly=self.cfg.hourly,temporal=self.cfg.temporal)
                raw=pd.concat([screen_pair(x,self.data.groups,self.data.y,pair) for pair in pairs],ignore_index=True)
                tmp=file.with_name(file.name+'.tmp'); raw.to_csv(tmp,index=False,compression='gzip'); tmp.replace(file)
            blocks.append(raw)
            if b%10==0: print('fit',fit,'parents',min(start+self.cfg.block_parents,len(parents)),'/',len(parents),flush=True)
        if blocks:
            summary,counts=aggregate(pd.concat(blocks,ignore_index=True),len(pairs),self.cfg)
            summary.to_csv(folder/'all_screen_summary.csv.gz',index=False)
            counts.to_csv(folder/'BH_family_counts.csv',index=False)
            candidates=summary.loc[summary.strict_pass].copy()
        else: candidates=pd.DataFrame(columns=['feature']+RANK[:-1]+['delta_min','delta_max'])
        candidates.to_csv(folder/'strict_pool.csv',index=False)
        features,drops=prune(self.data,candidates,[fit],self.cfg,self.cfg.k) if len(candidates) else ([],pd.DataFrame())
        drops.to_csv(folder/'pruning_drops.csv',index=False)
        write_json(finished,dict(features=features,fit_hives=fit,strict_pool_size=len(candidates),
                   n_selected=len(features),seconds=time.perf_counter()-begin,
                   status='ok' if features else 'empty_selection',pilot=self.pilot))
        return features,candidates
