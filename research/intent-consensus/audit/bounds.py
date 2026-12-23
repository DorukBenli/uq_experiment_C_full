import csv, json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

HERE=Path(__file__).resolve().parents[1]
def allocate(s):
    n=len(s); quota=n/2; cutoff=np.sort(s)[-int(np.ceil(quota))]
    above=s>cutoff; tie=s==cutoff
    return above+tie*((quota-above.sum())/tie.sum())
def solve(h,d,y):
    n=len(y); constraints=[]
    for i in range(n):
        for j in range(n):
            if i!=j and h[i]>=h[j] and d[i]>=d[j]:
                c=np.zeros(n); c[j]=1; c[i]=-1; constraints.append(c)
    A=np.array(constraints) if constraints else None
    opt=linprog(-y,A_ub=A,b_ub=np.zeros(len(constraints)) if constraints else None,
                A_eq=np.ones((1,n)),b_eq=[n/2],bounds=(0,1),method='highs')
    assert opt.success,opt.message
    w=opt.x; assert abs(w.sum()-n/2)<1e-7 and min(w)>-1e-7 and max(w)<1+1e-7
    assert A is None or (A@w).max()<1e-7
    wh=allocate(h); assert A is None or (A@wh).max()<1e-7
    wu=allocate(y); assert y@w+1e-7>=y@wh and y@wu+1e-7>=y@w
    return w

def tests():
    y=np.array([1.,-1.,0.,1.]); h=np.zeros(4); d=np.zeros(4); w=solve(h,d,y)
    assert np.allclose(w,.5) and abs(y@w-y.mean()*2)<1e-8
    h=np.array([2.,1.,0.,0.]); d=np.array([2.,1.,0.,0.]); y=np.array([1.,-1.,1.,-1.]); w=solve(h,d,y)
    assert np.allclose(w[2],w[3]) and abs(w.sum()-2)<1e-8
    y=np.zeros(3); w=solve(np.arange(3.),np.arange(3.),y); assert abs(y@w)<1e-8
    y=np.array([1.,-1.]); w=solve(np.array([0.,1.]),np.array([1.,0.]),y); assert np.allclose(w,[1,0])
tests()
results={}
for m in ('qwen','llama'):
 for turn in (2,3):
    with (HERE/'experiments/results'/f'{m}-turn{turn}-D.csv').open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
    topics=sorted(set(r['topic'] for r in rows)); assert len(topics)==51 and len(rows)==(450 if turn==2 else 449)
    stats=[]
    for topic in topics:
        r=[x for x in rows if x['topic']==topic]; h=np.array([float(x['H']) for x in r]); d=np.array([float(x['D']) for x in r]); pre=np.array([float(x['pre']) for x in r]); y=np.array([float(x['post'])-float(x['pre']) for x in r]);
        w=solve(h,d,y); wh=allocate(h); wo=allocate(y); saved=np.array([float(x['w_H']) for x in r]); assert np.allclose(wh,saved)
        stats.append({'topic':topic,'n':len(r),'entropy':float(np.mean(pre+wh*y)),'upper':float(np.mean(pre+w*y)),'oracle':float(np.mean(pre+wo*y)),'quota_error':float(abs(w.sum()-len(r)/2)),'weights':w.tolist()})
    e=np.mean([x['entropy'] for x in stats]); u=np.mean([x['upper'] for x in stats]); o=np.mean([x['oracle'] for x in stats]); assert e<=u+1e-9 and u<=o+1e-9
    results[f'{m}_turn{turn}']={'n':len(rows),'topics':len(topics),'entropy':e,'monotone_upper':u,'oracle':o,'gain_vs_entropy':u-e,'oracle_headroom':o-e,'fraction_oracle_headroom':(u-e)/(o-e) if o>e else None,'per_topic':stats}
# Independently enumerate rational rank crossings and compare the other worker's sweep.
from fractions import Fraction
from functools import lru_cache

def rank2(x):
    return [sum(v<z for v in x)*2+sum(v==z for v in x)-1 for z in x]
def grid(points):
    boundaries=sorted(points|{Fraction(0),Fraction(1)})
    return sorted(set(boundaries)|{(a+b)/2 for a,b in zip(boundaries,boundaries[1:])})
blend_path=HERE/'experiments/results/blend.json'
if blend_path.exists():
 worker=json.loads(blend_path.read_text(encoding='utf8'))
 for model in ('qwen','llama'):
  for turn in (2,3):
   with (HERE/'experiments/results'/f'{model}-turn{turn}-D.csv').open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
   groups=[]
   for topic in sorted(set(r['topic'] for r in rows)):
    rr=[r for r in rows if r['topic']==topic]; h=rank2([float(r['H']) for r in rr]); d=rank2([float(r['D']) for r in rr]); y=[int(float(r['post'])-float(r['pre'])) for r in rr]; pts=set()
    for i in range(len(rr)):
     for j in range(i):
      den=(d[i]-h[i])-(d[j]-h[j]); num=h[j]-h[i]
      if den:
       a=Fraction(num,den)
       if 0<a<1: pts.add(a)
    groups.append((h,d,y,pts))
   @lru_cache(None)
   def effect(i,a):
    h,d,y,_=groups[i]; n=len(h)
    def alloc_exact(z):
     scores=[a.denominator*u+a.numerator*(v-u) for u,v in zip(h,z)]; c=sorted(scores)[-((n+1)//2)]; ng=sum(t>c for t in scores); eq=sum(t==c for t in scores)
     return [Fraction(1) if t>c else (Fraction(n,2)-ng)/eq if t==c else Fraction(0) for t in scores]
    w=alloc_exact(d); b=alloc_exact(h)
    return sum((u-v)*z for u,v,z in zip(w,b,y))/n
   allpoints=set().union(*(g[3] for g in groups)); candidates=grid(allpoints)
   totals=[sum((effect(i,a) for i in range(51)),Fraction(0))/51 for a in candidates]; mx=max(totals); winners=[a for a,v in zip(candidates,totals) if v==mx]
   other=worker['arms'][f'{model}-turn{turn}']; assert abs(float(mx)-other['oracle_gain'])<1e-12
   assert set(map(str,winners))==set(other['oracle_maximizing_candidates'])
   assert len(allpoints)==other['breakpoints'] and len(candidates)==other['candidate_count']
   folds=[]
   for k in range(51):
    points=set().union(*(g[3] for i,g in enumerate(groups) if i!=k)); options=grid(points)
    vals=[sum((effect(i,a) for i in range(51) if i!=k),Fraction(0))/50 for a in options]; best=max(vals)
    chosen=next(a for a,v in zip(options,vals) if float(best-v)<=1e-12); folds.append(effect(k,chosen))
    assert str(chosen)==other['folds'][k]['weight'] and abs(float(folds[-1])-other['folds'][k]['heldout_gain'])<1e-12
   rng=np.random.default_rng(9421); draw=rng.integers(0,51,(10000,51)); held=np.array(list(map(float,folds))); ci=np.quantile(held[draw].mean(axis=1),[.025,.975])
   assert abs(held.mean()-other['crossfit_vs_H']['mean'])<1e-12 and np.allclose(ci,other['crossfit_vs_H']['ci95'],atol=1e-12,rtol=0)
   results[f'{model}_turn{turn}']['blend_check']={'breakpoints':len(allpoints),'candidates':len(candidates),'max_gain':float(mx),'maximizing_candidates':[str(x) for x in winners],'crossfit_gain':float(held.mean()),'crossfit_ci95':ci.tolist(),'folds_checked':51}
(HERE/'audit/bounds.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:{q:v for q,v in x.items() if q!='per_topic'} for k,x in results.items()},indent=2))
