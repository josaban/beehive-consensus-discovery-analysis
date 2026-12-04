"""Refit three classifiers using the saved training-local selections for each split."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from features import Data, path
from evaluation import choose, metrics

def predict(name, param, x, y, tr, va):
    impute=SimpleImputer(strategy='median',keep_empty_features=True)
    kwargs={}
    if name=='LR':
        model=make_pipeline(impute,StandardScaler(),LogisticRegression(C=param,class_weight='balanced',max_iter=3000,random_state=42))
    elif name=='RF':
        model=make_pipeline(impute,RandomForestClassifier(n_estimators=500,min_samples_leaf=3,max_features='sqrt',class_weight='balanced_subsample',random_state=42,n_jobs=2))
    else:
        alpha,width=param
        model=make_pipeline(impute,StandardScaler(),MLPClassifier(hidden_layer_sizes=(width,),alpha=alpha,early_stopping=True,validation_fraction=.15,n_iter_no_change=30,max_iter=600,random_state=42))
        kwargs['mlpclassifier__sample_weight']=compute_sample_weight('balanced',y[tr])
    model.fit(x.loc[tr],y[tr],**kwargs)
    return model.predict_proba(x.loc[va])[:,1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint_root');parser.add_argument('reference');parser.add_argument('output')
    args=parser.parse_args()
    d=Data.load(args.checkpoint_root);ref=path(args.reference);out=path(args.output);out.mkdir(exist_ok=True,parents=True)
    scores=[];preds=[]
    for branch in ['discovery_atlas','nested_selector']:
        for h in d.hives:
            folder=ref/branch/f'outer_{h}'
            def read(name):return json.loads((folder/name).read_text())
            test=d.groups==h
            splits=[]
            for item in read('inner_contracts.json'):
                fit=item['fit_hives'];v=item['validation_hive']
                splits.append((d.selected(item['features'],fit),d.fit_mask(fit),d.groups==v))
            outer=d.selected(read('outer_features.json'),[g for g in d.hives if g!=h])
            for model,grid in [('LR',[.1,1.,10.]),('RF',[None]),('MLP',[(a,w) for a in [.001,.01] for w in [32,64]])]:
                candidates=[]
                for param in grid:
                    oof=np.full(len(test),np.nan)
                    for x,tr,va in splits:oof[va]=predict(model,param,x,d.y,tr,va)
                    best,curve=choose(d.y[~test],oof[~test],d.groups[~test])
                    mean=curve.sort_values(['pooled_score','macro_f1','threshold'],ascending=[False,False,True]).iloc[0]
                    ts={'fixed':.5,'minimax':best['threshold'],'mean':mean.threshold,'prior':np.clip(np.quantile(oof[~test],(d.y[~test]==0).mean()),.01,.99)}
                    candidates.append((best['pooled_score'],param,ts))
                _,param,ts=max(candidates,key=lambda x:x[0])
                prob=predict(model,param,outer,d.y,~test,test)
                for mode,t in ts.items():
                    m=metrics(d.y[test],prob,t)
                    scores.append(dict(branch=branch,hive=h,model=model,mode=mode,threshold=t,param=str(param),ap=average_precision_score(1-d.y[test],1-prob),**m))
                pred=d.frame.loc[test,['dt','orig_file','queen_presence']].copy()
                pred=pred.assign(branch=branch,hive=h,model=model,prob=prob,threshold=ts['minimax'])
                preds.append(pred)
            print(branch,h,flush=True)
    df=pd.DataFrame(scores)
    old=pd.read_csv(ref/'per_fold_metrics.csv').set_index(['branch','outer_test']).sort_index()
    new=df.query("model=='LR' and mode=='minimax'").set_index(['branch','hive']).sort_index()
    for col in ['threshold','macro_f1','absent_TP','absent_FP']:np.testing.assert_allclose(old[col],new[col])
    df.to_csv(out/'metrics.csv',index=False)
    pd.concat(preds).to_csv(out/'predictions.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
