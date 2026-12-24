"""Independent third-turn result and LP audit. Usage: python check_turns.py STUDY_TURNS_DIR"""
import sys,json,csv,glob
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
P=Path(__file__).resolve().parents[1]; R=P.parent/'reply-value/local-data/records.jsonl'; results=P/'experiments/results'; dest=Path(sys.argv[1])
rows=[json.loads(x) for x in R.read_text(encoding='utf8').splitlines()]; rows=[r for r in rows if r['q3'] and r['a3']]; assert len(rows)==449
summary=json.loads((dest/'turns.json').read_text(encoding='utf8'))
def read(path):return [json.loads(x) for x in path.read_text(encoding='utf8').splitlines()]
def label(r,o,arm):
 ids=[x['id'] for x in r['options']]; assert o['id']==r['id'] and o['option_ids']==ids
 x=o['arms'][arm]; f=np.array(x['f']); z=np.array(x['r']); assert len(f)==len(ids) and len(z)==len(ids) and np.isfinite(f).all() and np.isfinite(z).all() and min(f)>=0 and min(z)>=0 and abs(sum(f)-1)<1e-5 and abs(sum(z)-1)<1e-5
 p=(f/f.sum()+z/z.sum())/2; return float(min(ids[i] for i in np.flatnonzero(p==max(p)))==r['facet_id'])
def lp(g1,g2,groups,two,exact=False):
 sizes=np.array([len(g) for g in groups]); n=sum(sizes); a=np.array([np.mean(g1[g]) for g in groups])*sizes; b=np.array([np.mean(g2[g]) for g in groups])*sizes; k=len(groups)
 c=-np.r_[a,b]; per=np.zeros((k,2*k)); per[np.arange(k),np.arange(k)]=1; per[np.arange(k),np.arange(k)+k]=1; cost=np.r_[sizes,2*sizes][None,:]
 res=linprog(c,A_ub=np.vstack([per] if exact else [per,cost]),b_ub=np.r_[np.ones(k)] if exact else np.r_[np.ones(k),n*.5], A_eq=cost if exact else None,b_eq=[n*.5] if exact else None,bounds=[(0,1)]*k+([(0,1)]*k if two else [(0,0)]*k),method='highs'); assert res.success; return -res.fun/n
for model,s in summary.items():
 full=next(results.glob(model+'-full-*/outputs')); third=next(results.glob(model+'-third-*/outputs'))
 conf=[json.loads((p/'config.json').read_text(encoding='utf8')) for p in (full,third)]
 for k in ['model','model_path','dtype','letter_token_ids','chat_template','enable_thinking']:assert conf[0][k]==conf[1][k],(model,k)
 a={x['id']:x for x in read(full/'results.jsonl')}; b={x['id']:x for x in read(third/'results.jsonl')}; assert len(a)==450 and len(b)==449 and set(b)=={r['id'] for r in rows}
 frames=list(csv.DictReader((dest/(model+'-allocations.csv')).open(encoding='utf8',newline=''))); assert [x['id'] for x in frames]==[r['id'] for r in rows]
 d=np.array([label(r,a[r['id']],'D_U') for r in rows]); t=np.array([label(r,a[r['id']],'T_U') for r in rows]); q=np.array([label(r,b[r['id']],'T3') for r in rows])
 for j,f in enumerate(frames):
  assert f['topic_id']==rows[j]['topic_id'] and all(float(f[k])==v[j] for k,v in [('D_U',d),('T_U',t),('third',q)])
 topics=sorted(set(r['topic_id'] for r in rows)); groups=[np.array([i for i,r in enumerate(rows) if r['topic_id']==t]) for t in topics]; assert len(groups)==51
 draws=np.random.default_rng(9421).integers(0,len(groups),(10000,len(groups)))
 arrays={}
 for name,pdata in s['policies'].items():
  p=np.array([[float(f[name+'_p'+str(j)]) for j in range(3)] for f in frames]); assert (p>=-1e-9).all() and np.allclose(p.sum(axis=1),1,atol=1e-9)
  value=p[:,0]*d+p[:,1]*t+p[:,2]*q; spend=p[:,1]+2*p[:,2]; assert all(spend[g].mean()<=.5+1e-9 for g in groups)
  assert np.allclose(value,[float(f[name+'_accuracy']) for f in frames],atol=1e-9)
  means=np.array([value[g].mean() for g in groups]); interval=np.quantile(means[draws].mean(axis=1),[.025,.975]); assert np.allclose([means.mean(),*interval],[pdata['accuracy']['estimate'],*pdata['accuracy']['ci95']],atol=1e-10)
  arrays[name]=means
  if name.startswith('oracle_') or name.startswith('forecast_'):
   for ix in groups:
    bins={}
    for i in ix:
     r=rows[i]; key=(r['request'],r['q1'],r['a1'],r['q2'],tuple((o['id'],o['text']) for o in r['options'])) if ('history' in name or name.startswith('forecast')) else i
     bins.setdefault(key,[]).append(i)
    gs=list(bins.values()); two=name.endswith('two'); exact=name.endswith('exact')
    if 'history' in name or name.startswith('forecast'):
     for group in gs: assert np.allclose(p[group],p[group[0]],atol=1e-9)
    if name.startswith('forecast'):
     g1=np.array([float(f['forecast_gain1']) for f in frames]);g2=np.array([float(f['forecast_gain2']) for f in frames])
    else:g1=t-d;g2=q-d
    actual=np.mean(p[ix,1]*g1[ix]+p[ix,2]*g2[ix]); expected=lp(g1,g2,gs,two,exact)
    assert abs(actual-expected)<1e-8,(model,name,actual,expected)
 for key,obj in s['contrasts'].items():
  x,y=key.split('_minus_'); z=arrays[x]-arrays[y]; ci=np.quantile(z[draws].mean(axis=1),[.025,.975]); assert np.allclose([z.mean(),*ci],[obj['accuracy']['estimate'],*obj['accuracy']['ci95']],atol=1e-10)
 print(model,'449 joined, 51 topics, LPs, accuracies and paired CIs verified')

