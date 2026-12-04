from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
import sys
O=Path(sys.argv[1])
p=pd.read_csv(O/'multimodel/predictions.csv').query("model=='LR'")
meta=pd.read_csv(sys.argv[2]).rename(columns={'hive number':'hive','file name':'orig_file'})
keys=['hive','orig_file']
s=p.merge(meta,on=keys,validate='many_to_one')
assert len(s)==2444 and (s.queen_presence==s['queen presence']).all()
from sklearn.metrics import f1_score
rows=[]
variables=['hive temp','hive humidity','hive pressure','weather temp','weather humidity','weather pressure','wind speed']
for v in variables:
 idx=s.branch.eq('nested_selector')
 _,edges=pd.qcut(pd.to_numeric(s.loc[idx,v],errors='coerce'),3,retbins=True)
 levels=pd.cut(pd.to_numeric(s[v],errors='coerce'),edges,labels=['Low','Mid','High'],include_lowest=True)
 for (level,branch),g in s.groupby([levels,'branch'],observed=True):
  y=g.queen_presence;pred=(g.prob>=g.threshold).astype(int)
  rows.append(dict(variable=v,level=level,branch=branch,n=len(g),low=edges[1],high=edges[2],macro_f1=f1_score(y,pred,average='macro',labels=[0,1]),absent_f1=f1_score(y,pred,pos_label=0)))
d=pd.DataFrame(rows);d.to_csv(O/'multimodel/context.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(8,4.2),sharey=True,layout='constrained')
for ax,metric,title in zip(axs,['macro_f1','absent_f1'],['Macro-F1','Absence F1']):
 for i,v in enumerate(variables):
  for j,(lv,color) in enumerate(zip(['Low','Mid','High'],['#0072b2','#cc6600','#24856c'])):
   g=d[(d.variable==v)&(d.level==lv)].set_index('branch')
   x=[g.loc[b,metric] for b in ['nested_selector','discovery_atlas']];y=i+(j-1)*.20
   ax.plot(x,[y,y],color=color,lw=.8);ax.scatter(x[0],y,color=color,s=18,label=lv if i==0 else None);ax.scatter(x[1],y,facecolor='white',edgecolor=color,s=18)
 ax.set_xlim(0,1);ax.set_title(title);ax.grid(axis='x',alpha=.2);ax.set_yticks(range(7),variables)
axs[0].invert_yaxis();axs[1].legend(fontsize=7,title='Tertile');fig.savefig(O/'LaTeX/figs/fig_environmental_context_stratification.png',dpi=220);plt.close(fig)
print(d.groupby('branch')[['macro_f1','absent_f1']].agg(['min','max']))

