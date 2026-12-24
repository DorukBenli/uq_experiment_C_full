"""Review-only stress test of frozen ClariQ scores, per order-check-plan.md."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
here=Path(__file__).resolve().parent
prior=here.parents[1]/'reply-value'
sys.path.insert(0,str(prior/'code'))
from cohort import load_data,features,top
from scores import allocation

def decision(stage,mode):
    if mode=='mean':
        return top(stage['mean_probs'])
    z=stage[mode]
    return top(dict(zip(z['option_ids'],z['probs'],strict=True)))

def evaluate(model):
    data,raw,prev=load_data(model)
    assert len(data)==len(raw)==len(prev)==450
    t=np.array([r["topic_id"] for r in raw])
    groups=[np.flatnonzero(t==s) for s in sorted(set(t))]
    a=[features(r)[0] for r in data]
    b,h=[allocation(np.array([z[k] for z in a]),groups) for k in ('B','entropy')]
    assert all(abs((b-h)[g].sum())<1.e-10 for g in groups)
    n=len(groups)
    draws=np.random.default_rng(9421).integers(0,n,(10000,n))
    def result(x):
        v=np.array([x[g].mean()*100 for g in groups]); z=v[draws].mean(1)
        return dict(estimate=v.mean(),ci95=np.quantile(z,[.025,.975]).tolist(),
                    adjusted=np.quantile(z,[.025/6,1-.025/6]).tolist())
    def correct(stage,order):
        return np.array([int(decision(z['stages'][stage],order)==r['facet_id']) for z,r in zip(prev,raw,strict=True)])
    for z in prev:
        for stage in ('pre','post'):
            s=z['stages'][stage]
            x,y=[dict(zip(s[o]['option_ids'],s[o]['probs'],strict=True)) for o in ['forward','reverse']]
            assert list(x)==list(y)[::-1] and set(x)==set(s['mean_probs'])
            assert max(abs((x[i]+y[i])/2-s['mean_probs'][i]) for i in x)<1e-6
    base=correct('pre','mean')
    truth=correct('post','mean')
    outcomes={}
    margins={}
    for mode in ['mean','forward','reverse']:
        d=correct('pre',mode)
        for case,q in [('fixed',truth),('both',correct('post',mode))]:
            g=q-d
            label=mode+'_'+case
            margins[label]=(b-h)*g
            outcomes[label]=dict(pre=result(d),post=result(q),random=result(d+g/2),
                B=result(d+b*g),entropy=result(d+h*g),margin=result(margins[label]),
                originally_fixed=int(sum((1-base)*truth)),retained_fixes=int(sum((1-base)*truth*(1-d)*q)),
                new_fixes=int(sum((1-d)*q*(1-(1-base)*truth))))
    for case in ['fixed','both']:
        change=margins['forward_'+case]-margins['reverse_'+case]
        if case=='fixed':
            np.testing.assert_allclose(change,(b-h)*(correct('pre','reverse')-correct('pre','forward')))
        outcomes['forward_minus_reverse_'+case]=result(change)
    return dict(topics=n,records=len(raw),results=outcomes)

if __name__=='__main__':
    result={m:evaluate(m) for m in ('llama','qwen')}
    for m,d in result.items():
        print(m,d['topics'])
        for k,v in d['results'].items():
            c=v['margin'] if 'margin' in v else v
            print(k, np.round([c['estimate'],*c['adjusted']],3), *([round(v[a]['estimate'],3) for a in ('B','entropy')] if 'margin' in v else []))
    with (here/'order-check.json').open('x',encoding='utf8') as f:
        json.dump(dict(unit='percent or percentage points, adjusted is Bonferroni 6',plan_sha256=hashlib.sha256((here/'order-check-plan.md').read_bytes()).hexdigest(),models=result),f,indent=2)
