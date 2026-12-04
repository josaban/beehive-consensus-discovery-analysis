"""Reapply the nine prespecified screening settings using exact cached sufficient statistics."""
from dataclasses import replace
from pathlib import Path
import json
import pandas as pd
from features import Data,path,write_json
from evaluation import run
from selection import Config,Experiment,prune

class Grid:
    def __init__(self,base,delta,hive):
        self.base=base;self.data=base.data;self.cfg=replace(base.cfg,class_delta=delta,hive_delta=hive)
        self.out=base.out.parent/'thresholds'/f'{delta}_{hive}';self.out.mkdir(parents=True,exist_ok=True)
        self.signature=f'{base.signature}-{delta}-{hive}';self.pilot=False
    def select(self,hives):
        fit=tuple(sorted(hives)); key='fit_'+'_'.join(map(str,fit))
        target=self.out/key;target.mkdir(exist_ok=True)
        if (target/'features.json').exists():
            return json.loads((target/'features.json').read_text()),pd.read_csv(target/'pool.csv')
        # A pair without an eligible test must fail the global strict gate even if
        # aggregation of available finite values alone would pass.
        original=self.base.out/key
        raw=pd.read_csv(original/'all_screen_summary.csv.gz')
        # Reconstruct the complete-case test mask from all original pair rows.
        n=len(fit)*(len(fit)-1)//2
        import numpy as np
        eligible=[]
        for f in original.glob('block_*.csv.gz'):
            b=pd.read_csv(f,usecols=['feature','p','delta','hive'])
            b=b.loc[np.isfinite(b[['p','delta','hive']]).all(axis=1)]
            counts=b.groupby('feature').size()
            eligible.extend(counts.index[counts==n])
        a=raw[raw.feature.isin(eligible)&(raw.q_max<=self.cfg.q_max)&
              (raw.effect_worst>=self.cfg.class_delta)&(raw.hive_worst<=self.cfg.hive_delta)&
              ((raw.delta_min>0)|(raw.delta_max<0))].copy()
        a.to_csv(target/'pool.csv',index=False)
        names,_=prune(self.data,a,[fit],self.cfg,cap=self.cfg.k) if len(a) else ([],None)
        write_json(target/'features.json',names)
        return names,a

if __name__=='__main__':
    r=path(Path(__file__).resolve().parent/'results_v1')
    d=Data.load(Path(__file__).resolve().parents[1])
    base=Experiment(d,r/'full',Config())
    for delta in [.4,.474,.55]:
        for hive in [.1,.147,.2]:
            if (delta,hive)==(.474,.147):continue
            e=Grid(base,delta,hive)
            print(delta,hive,run(e),flush=True)
