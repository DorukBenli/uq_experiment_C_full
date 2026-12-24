"""Independent path audit. Usage: python -B check_paths.py RAW_DIR RECORDS_PATH STUDY_DIR
Prints JSON; does not mutate data. Oracle is a descriptive hindsight LP.
"""
import sys,json,csv
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
MODELS=['q3_06','q3_17','q3_4','q3_8','q25_7','llama_8']
raw,records,study=map(Path,sys.argv[1:]); base=raw.parent/'results'
def read(p): return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def locate(root,pattern):
 x=list(root.glob(pattern)); assert len(x)==1,(pattern,len(x)); return x[0]
def decode(r,item,arm='T3'):
 ids=[x['id'] for x in r['options']]; assert item['option_ids']==ids
 z=item['arms'][arm]; a=np.array(z['f'],float); b=np.array(z['r'],float)
 assert a.shape==b.shape==(len(ids),) and np.isfinite(a).all() and np.isfinite(b).all() and (a>=0).all() and (b>=0).all() and abs(a.sum()-1)<1e-5 and abs(b.sum()-1)<1e-5
 p=(a/a.sum()+b/b.sum())/2; return float(min(ids[i] for i in np.flatnonzero(p==p.max()))==r['facet_id']),p
rows=read(records); rows=[r for r in rows if r['q3'] and r['a3']]; assert len(rows)==449 and len({r['id'] for r in rows})==449
ids=[r['id'] for r in rows]; groups=[np.array([i for i,r in enumerate(rows) if r['topic_id']==topic]) for topic in sorted({r['topic_id'] for r in rows})]; assert len(groups)==51
bootstrap=np.random.default_rng(9421).integers(0,len(groups),(10000,len(groups)))
def interval(x):
 m=np.array([np.mean(x[g]) for g in groups]); return {'estimate':float(m.mean()),'ci95':np.quantile(m[bootstrap].mean(1),[.025,.975]).tolist()}
def oracle(d,t,q):
 values=[]
 for ix in groups:
  n=len(ix); cost=np.r_[np.ones(n),2*np.ones(n)]; mat=np.zeros((n,2*n)); mat[np.arange(n),np.arange(n)]=1;mat[np.arange(n),np.arange(n)+n]=1
  opt=linprog(-np.r_[t[ix]-d[ix],q[ix]-d[ix]],A_ub=np.vstack([mat,cost]),b_ub=np.r_[np.ones(n),n*.5],bounds=(0,1),method='highs'); assert opt.success
  values.append(d[ix].mean()-opt.fun/n)
 return float(np.mean(values))
summary={}; alt_ids=None
for model in MODELS:
 path=locate(raw,model+'-paths-*/outputs'); entries=read(path/'results.jsonl'); z={x['id']:x for x in entries}; assert len(z)==len(entries)==958
 expected=set('question|'+i for i in ids)|set('repeat|'+i for i in ids); missing=set(z)-expected
 aset={k.removeprefix('alternate|') for k in missing if k.startswith('alternate|')}; aqset={k.removeprefix('alternateQ|') for k in missing if k.startswith('alternateQ|')}
 assert len(aset)==30 and aset==aqset and aset<=set(ids) and set(z)==expected|{'alternate|'+i for i in aset}|{'alternateQ|'+i for i in aset}
 if alt_ids is None:alt_ids=aset
 else:assert alt_ids==aset
 prev=read(locate(base,model+'-third-*/outputs')/'results.jsonl'); orig={x['id']:x for x in prev}; assert len(orig)==len(prev)==449 and set(orig)==set(ids)
 with (study/'turns'/f'{model}-allocations.csv').open(encoding='utf8',newline='') as f: frame=list(csv.DictReader(f))
 assert [r['id'] for r in frame]==ids
 d=np.array([float(x['D_U']) for x in frame]);t=np.array([float(x['T_U']) for x in frame]); old=np.array([float(x['third']) for x in frame]); assert all(np.isin(x,[0,1]).all() for x in (d,t,old))
 question=[]; repeat=[]; alternate=old.copy(); alternateq=[]; drift=[]; old_acc=[]
 for i,r in enumerate(rows):
  k=r['id']; y,p=decode(r,orig[k]);old_acc.append(y); q,_=decode(r,z['question|'+k]); question.append(q); v,pr=decode(r,z['repeat|'+k]);repeat.append(v);drift.append(float(np.max(np.abs(p-pr))))
  if k in aset:
   alternate[i]=decode(r,z['alternate|'+k])[0];alternateq.append(decode(r,z['alternateQ|'+k])[0])
 assert np.array_equal(old,np.array(old_acc)); question=np.array(question); repeat=np.array(repeat); p1=np.array([float(x['forecast_two_p1']) for x in frame]);p2=np.array([float(x['forecast_two_p2']) for x in frame]); delta=p2*(alternate-old)/2
 cases=(d==0)&(t==0)&(old==1)
 if model=='q3_4': assert cases.sum()==19
 one=d+p1*(t-d)+p2*(old-d)
 summary[model]={'wrong_wrong_right_count':int(cases.sum()),'question_only_correct_among_those':int(question[cases].sum()),'question_only_oracle_at_most_two':oracle(d,t,question),'original_oracle_at_most_two':oracle(d,t,old),'repeat_accuracy_disagreements':int(np.sum(old!=repeat)),'repeat_max_probability_drift':max(drift),'alternate_count':len(aset),'alternate_outcome_changes':int(np.sum(old!=alternate)),'alternate_question_correct':int(sum(alternateq)),'forecast_two_original':interval(one),'forecast_two_equal_path_mean':interval(one+delta),'forecast_two_mean_minus_original':interval(delta)}
print(json.dumps({'models':summary,'notes':'Question-only oracle substitutes q3-only endpoint at cost 2; it is a hindsight bound on that endpoint, not on actual-reply performance. Forecast allocation is fixed; alternate outcomes only replace 30 paired cases with their within-pair mean. CIs resample topics conditional on fixed forecasts.'},indent=2))
