"""Frozen upstream data and fit-set-specific feature construction (revision 2)."""
from __future__ import annotations
import hashlib
import json
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

VERSION = 'review2-nested-v1'
INDICATOR = re.compile(r'_(RV|MACD|MACD_Signal|MACD_Hist|RSI|Zscore)$')
# CMVN imposes near-zero mean and near-unit std. CV divides by near-zero mean.
# Ban every descendant, before any supervised screening; no performance-based choice.
DEGENERATE = re.compile(r'^(mfcc|logmel)_\d+_(mean|std|cv)(?:_|$)')
WINDOWS = ('6h', '12h', '24h')

def path(value):
    p = Path(value).expanduser().absolute()
    return Path('\\\\?\\'+str(p)) if os.name == 'nt' and not str(p).startswith('\\\\?\\') else p

def write_json(p, value):
    p=path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str), encoding='utf8')
    tmp.replace(p)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def parent_of(feature):
    return re.split(r'_deseas|_rolling_|_lag_|_rel_change_', feature, maxsplit=1)[0]

def base_of(parent):
    return INDICATOR.sub('', parent)

class Data:
    def __init__(self, frame, parents, source_hash=None):
        self.frame=frame.sort_values(['hive_number','dt']).reset_index(drop=True).copy()
        self.frame['dt']=pd.to_datetime(self.frame.dt, errors='raise')
        if self.frame[['hive_number','dt']].duplicated().any():
            raise ValueError('Duplicate hive/timestamp: ordering must be resolved explicitly')
        if not self.frame.queen_presence.isin([0,1]).all(): raise ValueError('Labels must be binary')
        if not np.array_equal(self.frame.hour.to_numpy(), self.frame.dt.dt.hour.to_numpy()):
            raise ValueError('Stored hour and datetime disagree')
        if len(set(parents))!=len(parents): raise ValueError('Duplicate parent names')
        self.original_parents=list(parents)
        self.excluded=[p for p in parents if DEGENERATE.match(p)]
        self.parents=sorted(set(parents)-set(self.excluded))
        self.groups=self.frame.hive_number.to_numpy()
        self.y=self.frame.queen_presence.to_numpy(dtype=int)
        self.hives=sorted(np.unique(self.groups).tolist())
        self.source_hash=source_hash or digest(pd.util.hash_pandas_object(self.frame,index=True).to_numpy().tobytes())

    @classmethod
    def load(cls, source_root):
        root=path(source_root)
        caches=sorted((root/'R1_8_Upstream_Ablations/upstream_cache').glob('upstream_*.pkl.gz'))
        if len(caches)!=1:
            raise ValueError('Expected exactly one validated R1.8 upstream checkpoint. Do not select one arbitrarily.')
        f=caches[0]; meta=json.loads(f.with_suffix('').with_suffix('.json').read_text(encoding='utf8'))
        # Local trusted checkpoint only. Never load a pickle from an untrusted source.
        df=pd.read_pickle(f)
        checksum=digest(pd.util.hash_pandas_object(df,index=True).to_numpy().tobytes())
        if checksum!=meta['stage_hash']: raise ValueError('Upstream checkpoint checksum mismatch')
        obj=cls(df,meta['parents'],checksum)
        if len(df)!=1222 or (obj.y==0).sum()!=158 or obj.hives!=[1,3,4,5]:
            raise ValueError('Unexpected cohort; review cohort changes before running')
        obj.source_file=str(f)
        return obj

    def fit_mask(self, fit_hives):
        if not set(fit_hives).issubset(self.hives) or len(set(fit_hives))<2:
            raise ValueError('Selection requires at least two distinct training hives')
        return np.isin(self.groups,fit_hives)

    def eligible_parents(self, fit_hives, pool=None):
        """Numerical stability gate on BASE summaries, before amplification.

        The gate depends only on training values, not validation/test values.
        Scale-relative 64-float32-epsilon guard removes near-constant bases.
        It does not claim that every remaining descriptor is biologically meaningful.
        """
        pool=self.parents if pool is None else list(pool)
        if not set(pool).issubset(self.parents): raise ValueError('Unsafe/unknown parent in candidate pool')
        tr=self.fit_mask(fit_hives); bases=sorted({base_of(p) for p in pool})
        accepted=set()
        for b in bases:
            if b not in self.frame: raise ValueError(f'Missing original base summary: {b}')
            x=self.frame.loc[tr,b].to_numpy(dtype=float); x=x[np.isfinite(x)]
            if len(x)<8 or len(x)<.8*tr.sum(): continue
            scale=max(float(np.max(np.abs(x))),np.finfo(float).tiny)
            if np.std(x)>64*np.finfo(np.float32).eps*scale: accepted.add(b)
        return [p for p in pool if base_of(p) in accepted]

    def hourly(self, parents, fit_hives):
        x=self.frame[parents].to_numpy(dtype=float)
        tr=self.fit_mask(fit_hives)&(self.y==1)
        if not tr.any(): raise ValueError('No queen-present training observations')
        hours=self.frame.hour.to_numpy(dtype=int)
        values=np.where(np.isfinite(x[tr]),x[tr],np.nan)
        count=np.isfinite(values).sum(0)
        mu=np.nanmean(values,axis=0); sd=np.nanstd(values,axis=0)
        mu=np.where(count>0,mu,0); sd=np.where((count>1)&(sd>1e-8),sd,1)
        means=np.tile(mu,(24,1)); scales=np.tile(sd,(24,1))
        for hour in range(24):
            mask=tr&(hours==hour)
            if mask.sum()<3: continue
            v=np.where(np.isfinite(x[mask]),x[mask],np.nan)
            n=np.isfinite(v).sum(0); m=np.nanmean(v,axis=0); s=np.nanstd(v,axis=0)
            valid=n>=2
            means[hour,valid]=m[valid]; scales[hour,valid]=np.where(s[valid]>1e-8,s[valid],1)
        return (x-means[hours])/(scales[hours]+1e-8)

    def generate(self, parents, fit_hives, hourly=True, temporal=True):
        if any(DEGENERATE.match(p) for p in parents): raise ValueError('Structurally excluded descriptor requested')
        raw=self.frame[parents].to_numpy(dtype=float)
        z=self.hourly(parents,fit_hives) if hourly else raw
        names=[p+'_deseas' for p in parents] if hourly else list(parents)
        frames=[pd.DataFrame(raw,columns=parents)]
        if hourly: frames.append(pd.DataFrame(z,columns=names))
        if temporal:
            parts=[]
            for h in self.hives:
                ix=np.flatnonzero(self.groups==h)
                f=pd.DataFrame(z[ix],index=pd.DatetimeIndex(self.frame.dt.iloc[ix]),columns=names)
                f=f.replace([np.inf,-np.inf],np.nan)
                # True elapsed-time windows [t-window,t), NOT shift(1) with shifted timestamps.
                # Missing observations stay missing; no backward fill or future interpolation.
                blocks=[]
                for window in WINDOWS:
                    roll=f.rolling(window,min_periods=1,closed='left')
                    for op in ('mean','std','min','max','range','median'):
                        v=roll.std(ddof=0) if op=='std' else roll.max()-roll.min() if op=='range' else getattr(roll,op)()
                        blocks.append(v.add_suffix(f'_rolling_{op}_{window}'))
                    target=f.index-pd.Timedelta(window)
                    pos=f.index.searchsorted(target,side='right')-1
                    lag=np.full(f.shape,np.nan); valid=pos>=0
                    lag[valid]=f.to_numpy()[pos[valid]]
                    blocks.append(pd.DataFrame(lag,index=f.index,columns=[n+f'_lag_{window}' for n in names]))
                    # Preserve missing lag history; imputation is fitted inside each training set.
                    with np.errstate(all='ignore'): relative=(f.to_numpy()-lag)/(np.abs(lag)+1e-8)
                    relative[~np.isfinite(relative)]=np.nan
                    blocks.append(pd.DataFrame(relative,index=f.index,columns=[n+f'_rel_change_{window}' for n in names]))
                part=pd.concat(blocks,axis=1); part.index=ix; parts.append(part)
            frames.append(pd.concat(parts).sort_index())
        result=pd.concat(frames,axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
        if result.columns.duplicated().any(): raise ValueError('Duplicate generated feature')
        return result

    def selected(self, names, fit_hives, **options):
        if not names: return pd.DataFrame(index=self.frame.index)
        parents=list(dict.fromkeys(parent_of(f) for f in names)); parts=[]
        for j in range(0,len(parents),32):
            block=self.generate(parents[j:j+32],fit_hives,**options)
            parts.append(block[[c for c in names if c in block]])
        return pd.concat(parts,axis=1)[names]

    def temporal_audit(self):
        rows=[]
        for h in self.hives:
            dt=pd.DatetimeIndex(self.frame.loc[self.groups==h,'dt']).as_unit('ns')
            gaps=np.diff(dt.asi8)/3.6e12
            for w in WINDOWS:
                target=dt-pd.Timedelta(w); pos=dt.searchsorted(target,side='right')-1; valid=pos>=0
                age=(dt.asi8[valid]-dt.asi8[pos[valid]])/3.6e12
                rows.append(dict(hive=h,window=w,n=len(dt),missing_lag=int((~valid).sum()),
                                 max_gap_hours=float(gaps.max()) if len(gaps) else None,
                                 max_actual_lag_hours=float(age.max()) if len(age) else None))
        return pd.DataFrame(rows)
