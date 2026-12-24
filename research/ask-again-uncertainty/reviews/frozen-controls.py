"""Retrospective comparison of two fixed rankings using saved outcomes only."""
from pathlib import Path
import json, unicodedata
import numpy as np
from threadpoolctl import threadpool_limits

here=Path(__file__).resolve().parent
p=here.parent

def load(f):
    return [json.loads(l) for l in f.read_text(encoding="utf8").splitlines()]

def match(x,y):
    def norm(t):return " ".join(unicodedata.normalize("NFKC",t).casefold().split())
    return int(bool(norm(x)) and "?" not in norm(x) and norm(x)==norm(y))

def average(r,k):
    return sum(match(r[k],a) for a in r["answers"])/2

def ranked_mass(scores,mult):
    # Recover boundary using a score threshold, explicitly share ties.
    order=np.argsort(-scores)
    budget=mult.sum(1,keepdims=True)/2
    i=(mult[:,order].cumsum(1)>=budget).argmax(1)
    cutoff=scores[order[i]][:,None]
    top=mult*(scores>cutoff)
    edge=mult*(scores==cutoff)
    result=top+edge*((budget-top.sum(1,keepdims=True))/edge.sum(1,keepdims=True))
    np.testing.assert_allclose(result.sum(1),budget.ravel())
    return result

def report(x):
    return (100*np.r_[x[0],np.quantile(x[1:],[.025,.975])]).tolist()

@threadpool_limits.wrap(limits=1)
def calculate(model):
    folder,=(p/'experiments/results').glob('holdout-'+model+'-study-*')
    raw=load(p/f'holdout/predictions/scores-{model}-U.jsonl')
    assert len(raw)==1608
    s=[np.array([z['scores'][k] for z in raw]) for k in ('joint_gain','JS')]
    ids,ix=np.unique([z['key'][0] for z in raw],return_inverse=True)
    assert len(ids)==402 and np.all(np.bincount(ix)==4)
    rng=np.random.default_rng(20261224)
    counts=np.vstack([np.ones(402,int),rng.multinomial(402,np.full(402,1/402),size=5000)])
    y={}
    for w in ('U','R'):
        a=load(folder/w/'results.jsonl')
        assert all([r['source_id'],r['dataset'],r['candidate_years']]==z['key'] for r,z in zip(a,raw,strict=True))
        t=np.array([(match(r['reply1'],r['answers'][0])+match(r['reply2'],r['answers'][1]))/2 for r in a])
        for c,k in [('P','placebo'),('N','neutral_named'),('D','direct'),('C','generic_reminder')]:
            if c=='C' and w=='R':continue
            y[w+c]=t-np.array([average(r,k) for r in a])
        # Identity independent of truthful outcomes.
        diff=np.array([average(r,'placebo')-average(r,'neutral_named') for r in a])
        np.testing.assert_array_equal(diff,y[w+'N']-y[w+'P'])
    targets=np.stack(list(y.values()),axis=1)
    result=[]
    for block in range(0,len(counts),100):
        mult=counts[block:block+100,ix]
        joint,js=[ranked_mass(v,mult) for v in s]
        result.append((joint-js)@targets/len(raw))
    contrasts=dict(zip(y,np.vstack(result).T))
    for w in ['U','R']:
        contrasts[w+'N_minus_'+w+'P']=contrasts[w+'N']-contrasts[w+'P']
    contrasts['RP_minus_UP']=contrasts['RP']-contrasts['UP']
    contrasts['RN_minus_UN']=contrasts['RN']-contrasts['UN']
    verified=json.loads((p/'holdout/predictions'/('predict-'+model+'.json')).read_text(encoding='utf8'))
    for k,target in [('UP','gain'),('UD','direct')]:
        np.testing.assert_allclose(report(contrasts[k]),100*np.array(verified['U']['pooled']['values']['joint_gain'][target]['vs_JS']),atol=1e-10)
    return {k:report(x) for k,x in contrasts.items()}

if __name__=='__main__':
    records={model:calculate(model) for model in ('llama','qwen')}
    out={'unit':'percentage points, [point, lower, upper], paired 95% percentile interval over 5000 question resamples, seed 20261224','margin':'joint trained and scored under U minus JS, at fixed half budget','estimates':records}
    with (here/'frozen-controls.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
    for model,x in records.items():
        print(model,{k:np.round(v,2).tolist() for k,v in x.items()})
