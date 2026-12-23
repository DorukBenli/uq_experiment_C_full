import csv,json,zipfile,time
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
T=time.monotonic(); P=Path(__file__).resolve().parents[1]; B=P.parent/'reply-value'
def rank(x): return [int(2*sum(a<v for a in x)+sum(a==v for a in x)-1) for v in x]
def grid(p):
 x=sorted(p|{F(0),F(1)}); return sorted(set(x)|{(a+b)/2 for a,b in zip(x,x[1:])})
def weight(h,d,a):
 s=[a.denominator*x+a.numerator*(y-x) for x,y in zip(h,d)]; n=len(s); c=sorted(s)[-((n+1)//2)]; quota=F(n,2); above=sum(x>c for x in s); tie=sum(x==c for x in s)
 return [F(1) if x>c else (quota-above)/tie if x==c else F(0) for x in s]
assert weight([0,2],[2,0],F(1,2))==[F(1,2)]*2
assert weight([0,2,4],[4,2,0],F(0))==[0,F(1,2),1]
with zipfile.ZipFile(B/'experiments/prior-scores.zip') as z: old={m:{x['id']:x for x in map(json.loads,z.read(m+'.jsonl').splitlines())} for m in ('qwen','llama')}
cut=json.loads((P/'experiments/results/cutoff.json').read_text(encoding='utf8'))
results={}
for m in ('qwen','llama'):
 for turn in (2,3):
  name=f'{m}-turn{turn}'
  def read(s):
   with (P/'experiments/results'/f'{name}{s}').open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
  rows=read('-D.csv'); cases=read('-cases.csv'); assert [r['id'] for r in rows]==[r['id'] for r in cases]
  # Independently average normalized priors within the saved visible-history group.
  groups={}
  for i,c in enumerate(cases):groups.setdefault(c['history_group'],[]).append(i)
  ph=np.empty(len(rows))
  for ix in groups.values():
   stage='pre' if turn==2 else 'post'; keys=list(old[m][rows[ix[0]]['id']]['stages'][stage]['mean_probs']); ps=[]
   for i in ix:
    p=old[m][rows[i]['id']]['stages'][stage]['mean_probs']; assert list(p)==keys
    v=np.array([p[k] for k in keys]); ps.append(v/v.sum())
   mean=np.mean(ps,axis=0); entropy=-sum(v*np.log(v) for v in mean if v>0)
   for i in ix: ph[i]=entropy; assert abs(entropy-float(cases[i]['history_H']))<1e-12
  out={}
  for pooled in (False,True):
   for orient in ('D','forward','reverse'):
    topics=[]
    for topic in sorted({r['topic'] for r in rows}):
     ix=[i for i,r in enumerate(rows) if r['topic']==topic]
     hv=[ph[i] if pooled else float(rows[i]['H']) for i in ix]
     dv=[np.mean([float(rows[j][orient]) for j in groups[cases[i]['history_group']]]) if pooled else float(rows[i][orient]) for i in ix]
     h=rank(hv); d=rank(dv); y=[int(float(rows[i]['post'])-float(rows[i]['pre'])) for i in ix]; pts=set()
     for i in range(len(ix)):
      for j in range(i):
       den=(d[i]-h[i])-(d[j]-h[j])
       if den:
        a=F(h[j]-h[i],den)
        if 0<a<1:pts.add(a)
     topics.append((h,d,y,pts))
    @lru_cache(None)
    def effect(i,a):
     h,d,y,_=topics[i]; w=weight(h,d,a); base=weight(h,d,F(0)); return sum((x-z)*v for x,z,v in zip(w,base,y))/len(y)
    points=set().union(*(g[3] for g in topics)); candidates=grid(points)
    val=lambda a:sum((effect(i,a) for i in range(51)),F(0))/51
    vals=[val(a) for a in candidates]; best=max(vals); winners=[str(a) for a,v in zip(candidates,vals) if v==best]; first=min(points|{F(1)}); right=first/2
    folds=[]; foldweights=[]
    for k in range(51):
     g=grid(set().union(*(x[3] for j,x in enumerate(topics) if j!=k)))
     train=[sum((effect(j,a) for j in range(51) if j!=k),F(0))/50 for a in g]; mx=max(train); a=next(a for a,v in zip(g,train) if float(mx-v)<=1e-12); foldweights.append(str(a));folds.append(effect(k,a))
    def summary(v):
     x=np.array([float(q) for q in v]); rng=np.random.default_rng(9421); boot=x[rng.integers(0,51,(10000,51))].mean(axis=1)
     return {'mean':float(x.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'nonzero_topics':int(np.count_nonzero(x)),'positive_topics':int((x>0).sum()),'negative_topics':int((x<0).sum())}
    equal=[effect(i,F(1,2)) for i in range(51)]; rf=[effect(i,right) for i in range(51)]
    info={'best_gain':float(best),'max_candidates':winners,'first_crossing':str(first),'first_interval_gain':float(val(right)),'equal':summary(equal),'fitted':summary(folds),'fold_weights':foldweights,'breakpoints':len(points)}
    if not pooled and orient=='D':
     assert abs(info['first_interval_gain']-cut[name]['right_limit']['delta'])<1e-12 and abs(info['equal']['mean']-cut[name]['equal']['delta'])<1e-12
     changed=0; rep=harm=F(0)
     for h,d,y,_ in topics:
      new=weight(h,d,right); oldw=weight(h,d,F(0)); changed+=sum(a!=b for a,b in zip(new,oldw))
      for a,b,v in zip(new,oldw,y):
       if v>0:rep+=(a-b)*v/len(y)/51
       if v<0:harm+=(a-b)*v/len(y)/51
     assert changed==cut[name]['right_limit']['allocations_changed'] and abs(float(rep)-cut[name]['right_limit']['repair_contribution'])<1e-12 and abs(float(harm)-cut[name]['right_limit']['harm_avoidance'])<1e-12
     info['cutoff_check']='passed: changes, signed repairs and harms'
    out[('pooled_' if pooled else '')+orient]=info
  results[name]=out
(P/'audit/orientations.json').write_text(json.dumps({'arms':results,'runtime_seconds':time.monotonic()-T},indent=2)+'\n',encoding='utf8')
for k,v in results.items():print(k,[(s,round(z['best_gain']*100,4),round(z['first_interval_gain']*100,4),round(z['fitted']['mean']*100,4)) for s,z in v.items()])
print('seconds',time.monotonic()-T)

