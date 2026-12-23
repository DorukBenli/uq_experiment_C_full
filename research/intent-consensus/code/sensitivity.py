"""Post-hoc robustness including exact symmetric sign flips over nonzero topic effects."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from collections import Counter
import numpy as np
import csv, json
from blend import ranks, crossings, candidates, weights, OUT, dump

def at(h,d,delta,alpha,rate=F(1,2)):
    def w(a):
        if rate==F(1,2):
            return weights(h,d,a)
        z=[(1-a)*i+a*j for i,j in zip(h,d)]
        k=rate*len(z)
        cut=sorted(z,reverse=True)[int(np.ceil(float(k)))-1]
        t=(k-sum(x>cut for x in z))/sum(x==cut for x in z)
        return [F(1) if x>cut else t if x==cut else F(0) for x in z]
    return sum((x-y)*z for x,y,z in zip(w(alpha),w(0),delta))/len(h)

def sign_p(e):
    nz = [abs(x) for x in e if x]
    assert len(nz)<18
    extreme=sum(abs(sum(x*s for x,s in zip(nz,signs)))>=abs(sum(e)) for signs in product([-1,1],repeat=len(nz)))
    return extreme/(2**len(nz))

def byarm(name,old):
    def rows(suffix):
        with (OUT/(name+suffix)).open(encoding='utf8',newline='') as f:
            return list(csv.DictReader(f))
    a,b=rows('-D.csv'),rows('-cases.csv')
    assert [r['id'] for r in a]==[r['id'] for r in b]
    topics=sorted(set(r['topic'] for r in a))
    result={}
    for pooled in (False,True):
        gs=[]
        for t in topics:
            i=[k for k,r in enumerate(a) if r['topic']==t]
            h=ranks([float(b[j]['history_H' if pooled else 'H']) for j in i])
            d=ranks([np.mean([float(a[k]['D']) for k in i if b[k]['history_group']==b[j]['history_group']])
                     if pooled else float(a[j]['D']) for j in i])
            y=[int(float(a[j]['post'])-float(a[j]['pre'])) for j in i]
            gs.append((h,d,y))
        points=set().union(*(crossings(h,d) for h,d,y in gs))
        grid=candidates(points)
        def effect(alpha,rate=F(1,2)):
            return [at(*g,alpha,rate) for g in gs]
        avg=lambda v:sum(v,F(0))/len(v)
        gain={z:avg(effect(z)) for z in grid}
        best=max(gain.values())
        half=F(1,2)
        if pooled:
            result.update(pooled_best=float(best),pooled_half=float(avg(effect(half))),
                          pooled_D=float(avg(effect(F(1)))),pooled_count=sum(x==best for x in gain.values()))
            continue
        assert abs(float(best)-old["oracle_gain"])<1.e-12
        e=effect(half)
        assert abs(float(avg(e))-old["half_vs_H"]["mean"])<1.e-12
        lo=max(z for z in grid if z<half)
        hi=min(z for z in grid if z>half)
        loo=[(sum(e)-x)/(len(e)-1) for x in e]
        result.update(half=float(avg(e)),left=float(gain[lo]),right=float(gain[hi]),
                      quarter_budget=float(avg(effect(half,F(1,4)))),three_quarter_budget=float(avg(effect(half,F(3,4)))),
                      p_signflip=sign_p(e),nonzero={k:float(x) for k,x in zip(topics,e) if x},
                      drop_one_range=[float(min(loo)),float(max(loo))])
    return result

if __name__=='__main__':
    assert sign_p([F(1),F(1),F(0)])==.5 and sign_p([0,0])==1.
    assert at([0,2],[2,0],[1,-1],F(1,2))==F(1,2)
    data=json.loads((OUT/'blend.json').read_text(encoding='utf8'))['arms']
    res={k:byarm(k,v) for k,v in data.items()}
    last=0.
    for j,v in enumerate(sorted(res.values(),key=lambda v:v['p_signflip'])):
        last=max(last,min(1.,(len(res)-j)*v['p_signflip']))
        v['p_holm_four']=last
    dump(OUT/'sensitivity.json',res)
    for k,v in res.items(): print(k,v)
