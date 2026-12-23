import json
from fractions import Fraction
from pathlib import Path
import numpy as np, pandas as pd
base=Path(__file__).resolve().parents[1]; out={}; rng=np.random.default_rng(9421)
fold=pd.read_csv(base/'experiments/results/blend-folds.csv',dtype={'topic':str})
boot=rng.integers(0,51,(10000,51))
lev=json.loads((base/'experiments/results/leverage.json').read_text())
for model in ['qwen','llama']:
 for turn in [2,3]:
  arm=f'{model}-turn{turn}'; df=pd.read_csv(base/f'experiments/results/{arm}-D.csv',dtype={'topic':str},float_precision='round_trip'); topics=sorted(df.topic.unique(), key=int); assert len(topics)==51
  df['d']=df.post-df.pre
  df['w_blend_ind']=0.0
  for _,g in df.groupby('topic'):
   score=g.H.rank(method='average')+g.D.rank(method='average'); cutoff=score.sort_values(ascending=False).iloc[(len(g)-1)//2]; higher=(score>cutoff).sum(); n_tied=(score==cutoff).sum(); df.loc[g.index,'w_blend_ind']=(score>cutoff).astype(float)+(score==cutoff).astype(float)*((len(g)/2-higher)/n_tied)
  df['w_B']=df.w_blend_ind
  f=fold[fold.arm==arm].set_index('topic'); assert set(topics)==set(f.index)
  effects={}
  for name in ['R','D','B','crossfit']:
   if name=='crossfit':
    vals=[]
    for t in topics:
     g=df[df.topic==t]; alpha=Fraction(f.loc[t,'weight']); h=(2*g.H.rank(method='average')).astype(int); z=(2*g.D.rank(method='average')).astype(int); score=[(1-alpha)*int(a)+alpha*int(b) for a,b in zip(h,z)]; cutoff=sorted(score,reverse=True)[(len(g)-1)//2]; hi=np.array([s>cutoff for s in score]); tie=np.array([s==cutoff for s in score]); w=hi.astype(float)+tie.astype(float)*((len(g)/2-hi.sum())/tie.sum()); value=np.mean((w-g.w_H.to_numpy())*g.d.to_numpy()); assert abs(value-f.loc[t,'heldout_gain'])<1e-10,(arm,t); vals.append(value)
    v=np.array(vals)
   else: v=np.array([((df[df.topic==t][f'w_{name}']-df[df.topic==t].w_H)*df[df.topic==t].d).mean() for t in topics])
   effects[name]={'mean':float(v.mean()),'ci95':np.quantile(v[boot].mean(axis=1),[.025,.975]).tolist(),'positive':int((v>1e-12).sum()),'negative':int((v< -1e-12).sum()),'zero':int((abs(v)<=1e-12).sum())}
  stats={}
  for name in ['D','B']:
   vals=[]
   for t in topics:
    g=df[df.topic==t]; x=(g[f'w_{name}']-g.w_H).to_numpy(); d=g.d.to_numpy(); pre=g.pre.to_numpy(); cell=np.array([x[pre==a].mean() for a in pre]); v=np.mean(x*d); selection=np.mean(cell*d); residual=np.mean((x-cell)*d); repair=np.mean(x*(d==1)); harm=np.mean(-x*(d==-1)); assert abs(v-selection-residual)<1e-12 and abs(v-repair-harm)<1e-12
    vals.append([v,selection,residual,repair,harm])
   ar=np.array(vals); stats[name]={'means':dict(zip(['effect','volume','residual','repair','harm'],ar.mean(axis=0).tolist())),'ci95':{k:np.quantile(ar[:,i][boot].mean(axis=1),[.025,.975]).tolist() for i,k in enumerate(['effect','volume','residual','repair','harm'])},'changed_rows':int((abs(df[f'w_{name}']-df.w_H)>1e-12).sum()),'changed_transition_rows':int(((abs(df[f'w_{name}']-df.w_H)>1e-12)&(df.d!=0)).sum())}
  err=df[df.pre==0]; win={'within':[0,0,0],'across':[0,0,0]}
  for _,i in err[err.d==1].iterrows():
   for _,j in err[err.d==0].iterrows():
    z=win['within' if i.topic==j.topic else 'across']; dif=i.D-j.D; z[0 if dif>1e-12 else 1 if abs(dif)<=1e-12 else 2]+=1
  auc={}
  for k,z in win.items(): auc[k]={'wins':z[0],'ties':z[1],'losses':z[2],'pairs':sum(z),'auc':(z[0]+z[1]/2)/sum(z) if sum(z) else None}
  z=[sum(win[k][i] for k in win) for i in range(3)]; auc['pooled']={'wins':z[0],'ties':z[1],'losses':z[2],'pairs':sum(z),'auc':(z[0]+z[1]/2)/sum(z) if sum(z) else None}
  lkey=model if turn==2 else model+'_turn3'
  for name in ['D','B']:
   expected=lev[lkey]['policies']['blend' if name=='B' else name]
   for v,k in [('effect','effect'),('volume','selection_component'),('residual','within_cell_component'),('repair','repair'),('harm','harm')]:
    assert abs(stats[name]['means'][v]-expected[k]['mean'])<1e-10,(arm,name,v)
  assert abs(auc['pooled']['auc']-lev[lkey]['auc']['pooled']['auc'])<1e-10
  out[arm]={'topics':len(topics),'effects':effects,'decomposition':stats,'repair_auc':auc}
path=base/'audit/independent-t12.json'; path.write_text(json.dumps(out,indent=2)+'\n')
for a,v in out.items():
 print(a, ' '.join(f"{k}: {100*x['mean']:+.4f}pp [{100*x['ci95'][0]:+.4f},{100*x['ci95'][1]:+.4f}] {x['positive']}/{x['negative']}/{x['zero']}" for k,x in v['effects'].items()))
 print('auc',v['repair_auc'])

