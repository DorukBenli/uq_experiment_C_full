"""Exploratory cross-fitted depth ablations, 449 complete records."""
import json,time
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from core import build,SCALAR_SIGNALS
import probes,frontier,allocation
from batch import MODELS,locate
from evaluate import read
import sys
raw,records,study=map(Path,sys.argv[1:])
dest=study/'turns'
if (dest/'ablations.json').exists():raise FileExistsError(dest/'ablations.json')
rows=read(records); ix=np.array([i for i,r in enumerate(rows) if r['q3'] and r['a3']]); rr=[rows[i] for i in ix]; topics=allocation.grouping([r['topic_id'] for r in rr]); hist=allocation.contexts(rr); n=len(rr); assert n==449
folds=[(np.setdiff1d(np.arange(n),te),te) for te in topics]
docs=[' '.join([r[k] for k in ('request','q1','a1','q2')]+[o['text'] for o in r['options']]) for r in rr]
rng=np.random.default_rng(9421); boot=rng.integers(0,len(topics),(10000,len(topics)))
def ci(x):
 m=np.array([x[g].mean() for g in topics]);return {'estimate':float(m.mean()),'ci95':np.quantile(m[boot].mean(1),[.025,.975]).tolist()}
out={}
with threadpool_limits(limits=1):
 lex=[probes.lexical(docs,tr,te) for tr,te in folds]
 for model in MODELS:
  folder=locate(raw,model+'-full-*/outputs'); df=build(rows,read(folder/'results.jsonl')).iloc[ix].reset_index(drop=True)
  frame=pd.read_csv(dest/(model+'-allocations.csv'),dtype={'id':str,'topic_id':str}); assert list(frame.id)==[r['id'] for r in rr]
  with np.load(folder/'hidden.npz',allow_pickle=False) as z:
   assert list(z['ids'])==[r['id'] for r in rows]; h=z['hidden'][ix].astype(float)
  scalar=df[list(SCALAR_SIGNALS)].to_numpy(float); uncertainty=df[['H','error']].to_numpy(float); y=np.column_stack([frame.T_U-frame.D_U,frame.third-frame.D_U]); pred={k:np.empty((n,2)) for k in ('joint','scalar','hidden','uncertainty','lexical')}
  for fold,(tr,te) in enumerate(folds):
   ks=probes.std_kernel(scalar,tr,te); kh=probes.kernel(h@h.T,tr,te); ku=probes.std_kernel(uncertainty,tr,te)
   for name,k in [('joint',probes.mix(ks,kh)),('scalar',ks),('hidden',kh),('uncertainty',ku),('lexical',lex[fold])]:pred[name][te]=probes.solve(k,y[tr])
  assert np.allclose(pred['joint'][:,0],frame.forecast_gain1,atol=1e-9) and np.allclose(pred['joint'][:,1],frame.forecast_gain2,atol=1e-9),model
  vals={}; alloc={}; base=frame.D_U.to_numpy(float)
  for name,z in pred.items():
   p=frontier._probabilities(z[:,0],z[:,1],topics,hist,'history',True); alloc[name]=p
   if name=='joint':assert np.allclose(p,frame[['forecast_two_p0','forecast_two_p1','forecast_two_p2']].to_numpy(),atol=1e-8)
   vals[name]=base+p[:,1]*y[:,0]+p[:,2]*y[:,1]
  out[model]={name:{'accuracy':ci(vals[name]),'minus_joint':ci(vals[name]-vals['joint']),'p0':ci(alloc[name][:,0]),'p1':ci(alloc[name][:,1]),'p2':ci(alloc[name][:,2]),'spend':ci(alloc[name][:,1]+2*alloc[name][:,2])} for name in pred}
  print(model,'complete joint matches',flush=True)
 result={'method':'Exploratory held-out-topic ridge alpha=1; 449 complete episodes, 51 topics; train-only standardized scalar or uncertainty, centered normalized hidden/lexical, equal scalar-hidden joint; history-constrained at-most 0.5 turn budget; 10000 topic bootstraps seed 9421; conditional on fitted predictions. Lexical char_wb TF-IDF 3-5 train-only.','models':out}
 with (dest/'ablations.json').open('x',encoding='utf8') as f:f.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
