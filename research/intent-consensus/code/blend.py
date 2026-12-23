import csv, json, sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'experiments'/'results'
sys.path.insert(0,str(ROOT.parent/'reply-value'/'code'))
from analyze import Replay
from cohort import dump

def ranks(values):
    """Twice ascending midrank, starting from zero; exact equal source values tie."""
    vals=list(values); order=sorted(range(len(vals)),key=vals.__getitem__); result=[0]*len(vals); i=0
    while i<len(vals):
        j=i+1
        while j<len(vals) and vals[order[j]]==vals[order[i]]: j+=1
        for k in order[i:j]: result[k]=i+j-1
        i=j
    return result

def crossings(h,d):
    result=set()
    for i in range(len(h)):
        for j in range(i):
            den=(d[i]-h[i])-(d[j]-h[j]); num=h[j]-h[i]
            if den:
                a=F(num,den)
                if 0<a<1: result.add(a)
    return result

def candidates(points):
    p=sorted({F(0),F(1)}|set(points))
    return sorted(set(p)|{(a+b)/2 for a,b in zip(p,p[1:])})

def weights(h,d,a):
    scores=[a.denominator*x+a.numerator*(y-x) for x,y in zip(h,d)]
    n=len(scores); cut=sorted(scores)[-((n+1)//2)]; above=sum(s>cut for s in scores); equal=sum(s==cut for s in scores)
    f=F(n,2); return [F(1) if s>cut else (f-above)/equal if s==cut else F(0) for s in scores]

def textfrac(x): return str(x.numerator) if x.denominator==1 else f'{x.numerator}/{x.denominator}'

def arm(model,turn):
    with (OUT/f'{model}-turn{turn}-D.csv').open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
    topics=sorted(set(r['topic'] for r in rows),key=int); groups=[]
    for topic in topics:
        ix=[i for i,r in enumerate(rows) if r['topic']==topic]
        h=ranks([float(rows[i]['H']) for i in ix]); d=ranks([float(rows[i]['D']) for i in ix]); delta=[int(float(rows[i]['post'])-float(rows[i]['pre'])) for i in ix]
        groups.append(dict(topic=topic,ix=ix,h=h,d=d,delta=delta,points=crossings(h,d)))
    assert len(groups)==51
    cache={}
    def effect(a):
        if a not in cache:
            out=[]
            for g in groups:
                w=weights(g['h'],g['d'],a); wh=weights(g['h'],g['d'],F(0)); out.append(sum((x-y)*z for x,y,z in zip(w,wh,g['delta']))/len(w))
            cache[a]=out
        return cache[a]
    allpts=set().union(*(g['points'] for g in groups)); cs=candidates(allpts)
    vals=[sum(effect(a),F(0))/len(groups) for a in cs]; best=max(vals); winners=[a for a,v in zip(cs,vals) if v==best]
    folds=[]; held=[]
    for k,g in enumerate(groups):
        points=set().union(*(q['points'] for j,q in enumerate(groups) if j!=k)); choices=candidates(points)
        v=[sum((x for j,x in enumerate(effect(a)) if j!=k),F(0))/50 for a in choices]; mx=max(v)
        winner=next(a for a,z in zip(choices,v) if float(mx-z)<=1e-12)
        held.append(effect(winner)[k]); folds.append(dict(topic=g['topic'],weight=textfrac(winner),train_gain=float(v[choices.index(winner)]),heldout_gain=float(held[-1]),heldout_D=float(effect(F(1))[k]),heldout_half=float(effect(F(1,2))[k])))
    def summ(v):
        a=np.asarray([float(x) for x in v]); rng=np.random.default_rng(9421); draw=rng.integers(0,len(a),(10000,len(a))); boot=a[draw].mean(1)
        return dict(mean=float(a.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),topics_pos_neg=[int((a>1e-12).sum()),int((a< -1e-12).sum())])
    bp=sorted({F(0),F(1)}|allpts)
    positive_length=sum((b-a for a,b in zip(bp,bp[1:]) if sum(effect((a+b)/2),F(0))>0),F(0))
    output=dict(positive_interval_length=float(positive_length),positive_interval_length_exact=textfrac(positive_length),model=model,turn=turn,n=len(rows),topics=len(groups),breakpoints=len(allpts),candidate_count=len(cs),oracle_gain=float(best),oracle_maximizing_candidates=[textfrac(a) for a in winners],oracle_maximizing_open_intervals=[[textfrac(a),textfrac(b)] for a,b in zip(sorted({F(0),F(1)}|allpts),sorted({F(0),F(1)}|allpts)[1:]) if (a+b)/2 in winners],positive_candidates=sum(v>0 for v in vals),positive_candidate_fraction=sum(v>0 for v in vals)/len(vals),crossfit_vs_H=summ(held),crossfit_vs_D=summ([v-z for v,z in zip(held,effect(F(1)))]),crossfit_vs_half=summ([v-z for v,z in zip(held,effect(F(1,2)))]),D_vs_H=summ(effect(F(1))),half_vs_H=summ(effect(F(1,2))),folds=folds)
    return output,groups,effect

def tests():
    assert ranks([1.,1.,3.])==[1,1,4]
    assert crossings([0,2],[2,0])=={F(1,2)}
    assert weights([0,2],[2,0],F(1,2))==[F(1,2),F(1,2)]
    assert weights([0,2,4],[4,2,0],F(0))==[0,F(1,2),1]
    assert candidates({F(1,2)})==[F(0),F(1,4),F(1,2),F(3,4),F(1)]
    print('exact rank, crossings, fractional ties and candidate tests passed',flush=True)

if __name__=='__main__':
    tests()
    if '--test' in sys.argv: sys.exit()
    arms={}; raw={}
    for turn in (2,3):
        for model in ('qwen','llama'):
            key=f'{model}-turn{turn}'; arms[key],groups,effect=arm(model,turn); raw[key]=(groups,effect)
            print(key,arms[key]['oracle_gain'],arms[key]['crossfit_vs_H'],flush=True)
    points=set().union(*(g['points'] for groups,_ in raw.values() for g in groups)); cs=candidates(points)
    good=[a for a in cs if all(sum(effect(a),F(0))>0 for _,effect in raw.values())]
    bp=sorted({F(0),F(1)}|points)
    length=sum((b-a for a,b in zip(bp,bp[1:]) if all(sum(effect((a+b)/2),F(0))>0 for _,effect in raw.values())),F(0))
    with (OUT/'blend-curve.csv').open('w',encoding='utf8',newline='') as f:
        names=list(raw); w=csv.writer(f); w.writerow(['a_fraction','a_float','type',*names])
        for a in cs:
            kind='endpoint' if a in (F(0),F(1)) else 'crossing' if a in points else 'midpoint'
            w.writerow([textfrac(a),float(a),kind,*[float(sum(effect(a),F(0))/len(groups)) for groups,effect in raw.values()]])
    results=dict(arms=arms,uniform_positive=dict(positive_interval_length=float(length),positive_interval_length_exact=textfrac(length),any=bool(good),candidate_count=len(cs),positive_candidates=[textfrac(a) for a in good],positive_fraction=len(good)/len(cs),definition='Each arm mean gain strictly positive; point and interval-midpoint candidate representatives.'))
    dump(OUT/'blend.json',results)
    with (OUT/'blend-folds.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['arm','topic','weight','train_gain','heldout_gain','heldout_D','heldout_half']); w.writeheader()
        for name,result in arms.items():
            for r in result['folds']: w.writerow(dict(arm=name,**r))
    print('uniform positive',bool(good),'candidate fraction',len(good)/len(cs),flush=True)
