"""Reproduce the fixed-cardinality sensitivity, nesting control and ablations."""
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pandas as pd
from features import Data, path, write_json
from selection import Config, Experiment
from evaluation import run, metrics, choose, fit_predict, C_GRID

class Capped:
    def __init__(self, base, k):
        self.base=base
        self.cfg=replace(base.cfg,k=k)
        self.out=base.out.parent/f'cap_{k}'
        self.out.mkdir(exist_ok=True)
        self.data=base.data
        self.signature=base.signature+f'-cap-{k}'
        self.pilot=False
    def select(self,hives):
        names,pool=self.base.select(hives)
        return names[:self.cfg.k],pool

def nesting_control(base):
    """Keep corrected transforms, fixed K13 and outer selections; share these during inner tuning."""
    data=base.data
    rows=[]
    for outer in data.hives:
        fit=[h for h in data.hives if h!=outer]
        names,_=base.select(fit)
        x=data.selected(names,fit)
        tr=data.fit_mask(fit)
        candidates=[]
        for c in C_GRID:
            p=np.full(len(data.y),np.nan)
            for val in fit:
                mask=data.groups==val
                p[mask]=fit_predict(x,data.y,tr&~mask,mask,c,base.cfg.seed)
            best,_=choose(data.y[tr],p[tr],data.groups[tr])
            candidates.append((best['pooled_score'],-c,best['threshold']))
        _,neg_c,t=max(candidates)
        p=fit_predict(x,data.y,tr,~tr,-neg_c,base.cfg.seed)
        rows.append(dict(hive=outer,C=-neg_c,threshold=t,**metrics(data.y[~tr],p,t)))
    pd.DataFrame(rows).to_csv(base.out.parent/'outer_shared_nesting_control.csv',index=False)

def main():
    root=path(Path(__file__).resolve().parent/'results_v1')
    d=Data.load(Path(__file__).resolve().parents[1])
    cfg=Config()
    base=Experiment(d,root/'full',cfg)
    if not (base.out/'summary.json').exists(): raise RuntimeError('Complete primary analysis required')
    capped=run(Capped(base,10),include_atlas=False)
    atlas=json.loads((base.out/'summary.json').read_text())['branches']['discovery_atlas']['macro_f1']
    matched=capped['branches']['nested_selector']['macro_f1']
    write_json(root/'equal_cardinality.json',dict(atlas=atlas,selector=matched,gap=atlas-matched if matched is not None else None))
    nesting_control(base)
    for name,opts in [('no_indicators',dict(indicators=False)),('no_cross_record_temporal',dict(indicators=False,temporal=False)),('no_hourly',dict(hourly=False)),('no_pruning',dict(pruning=False)),('no_hive_gate',dict(enforce_hive=False))]:
        print('Component',name,flush=True)
        run(Experiment(d,root/name,replace(cfg,**opts)))

if __name__=='__main__': main()
