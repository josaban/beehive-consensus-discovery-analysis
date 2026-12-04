"""Fold-local conventional selectors on the same strict, pruned shortlist."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from selection import Config,Experiment,prune
from features import Data,path,write_json
from evaluation import run,metrics

def model(c=1.,ratio=0.):
    return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),
        LogisticRegression(C=c,l1_ratio=ratio,solver='saga' if ratio else 'lbfgs',
            class_weight='balanced',max_iter=10000,tol=.001,random_state=42))

class Conventional:
    def __init__(self,base,method):
        self.base=base; self.data=base.data;self.cfg=base.cfg;self.pilot=False
        self.method=method;self.out=base.out.parent/method;self.out.mkdir(exist_ok=True)
        self.signature=base.signature+'-'+method+'-v1'

    def select(self,hives):
        fit=tuple(sorted(hives)); file=self.out/('features_'+'_'.join(map(str,fit))+'.json')
        if file.exists():return json.loads(file.read_text())['features'],None
        _,pool=self.base.select(fit)
        names,_=prune(self.data,pool,[fit],self.cfg,cap=50)
        if not names:return [],None
        x=self.data.selected(names,fit).loc[self.data.fit_mask(fit)].to_numpy()
        groups=self.data.groups[self.data.fit_mask(fit)]
        y=self.data.y[self.data.fit_mask(fit)]
        def score(cols,c,ratio):
            scores=[];oof=np.empty(len(y))
            for h in fit:
                v=groups==h
                m=model(c,ratio).fit(x[~v][:,cols],y[~v])
                oof[v]=m.predict_proba(x[v][:,cols])[:,1]
                scores.append(metrics(y[v],oof[v])['macro_f1'])
            return metrics(y,oof)['macro_f1'],np.std(scores,ddof=1)/np.sqrt(len(scores))
        trace=[]
        if self.method=='sfs':
            cols=[]
            while len(cols)<min(13,len(names)):
                best=max((score(cols+[j],1.,0.)[0],-j) for j in range(len(names)) if j not in cols)
                cols.append(-best[1]);trace.append(dict(step=len(cols),score=best[0],feature=names[cols[-1]]))
        else:
            cols=list(range(len(names)))
            for c in [.003,.01,.03,.1,.3,1.,3.]:
                for ratio in [.25,.5,.75,.9,1.]:
                    s,se=score(cols,c,ratio)
                    m=model(c,ratio).fit(x,y)
                    selected=np.flatnonzero(np.abs(m[-1].coef_[0])>1e-8).tolist()
                    trace.append(dict(C=c,ratio=ratio,score=s,se=se,n=len(selected),columns=selected))
            best=max(trace,key=lambda r:r['score'])
            eligible=[r for r in trace if r['score']>=best['score']-best['se'] and r['n']>0]
            cols=min(eligible,key=lambda r:(r['n'],-r['score'],r['C'],-r['ratio']))['columns'] if eligible else []
        selected=[names[i] for i in cols]
        write_json(file,dict(fit=fit,strict_pool=len(pool),shortlist=names,features=selected,trace=trace))
        return selected,None

if __name__=='__main__':
    r=path(Path(__file__).resolve().parent/'results_v1')
    d=Data.load(Path(__file__).resolve().parents[1])
    base=Experiment(d,r/'full',Config())
    with threadpool_limits(limits=1):
        for method in ['elasticnet','sfs']:
            print(method,run(Conventional(base,method),include_atlas=False),flush=True)
