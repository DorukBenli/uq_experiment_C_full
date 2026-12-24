"""Independent row scoring, raw A/B reconstruction and paired resampling."""
import json, random, unicodedata
from pathlib import Path
import numpy as np
from scipy.special import xlogy
from scipy.stats import rankdata


def clean(s):
    return ' '.join(unicodedata.normalize('NFKC',str(s)).casefold().split())


def selectors(scores, frac=.5):
    """Fractional selection from descending ordinal intervals, vectorized by draw."""
    x=np.asarray(scores)
    lo=rankdata(-x, method='min', axis=-1)-1
    hi=rankdata(-x, method='max', axis=-1)
    return np.clip((x.shape[-1]*frac-lo)/(hi-lo),0,1)


def evaluate(rows):
    forecasts=[]
    for k in ('p0','p1','p2','ask'):
        ab=np.array([r[k+'_raw_ab'] for r in rows])
        assert np.allclose(ab.sum(-1),1,atol=2e-6)
        prob=(ab[:,0,0]+ab[:,1,1])*.5
        assert np.array_equal(prob,[r[k] for r in rows])
        forecasts.append(prob)
    p,x,y,ask=forecasts
    # Construct the complete 2-by-2 action table from the two ordered branch scores.
    a=np.stack([x,1-x,y,1-y],axis=1).reshape(-1,2,2)
    mix=a.mean(1)
    value=a.max(-1).mean(1)
    s=value-np.where(p==.5,.5,mix[np.arange(len(p)),(p<.5).astype(int)])
    js=(xlogy(a,a)-xlogy(a,mix[:,None,:])).sum(2).mean(1)
    menu=np.array([[clean(t) for t in r['vocabulary']] for r in rows])
    gold=np.array([[clean(t) for t in r['answers']] for r in rows])
    ids=np.array([[clean(t) for t in r['candidate_years']] for r in rows])
    out={}
    for k in ('direct','placebo','reply1','reply2','neutral_named'):
        if k not in rows[0]: continue
        text=np.array([clean(r[k]) for r in rows])
        hit=(text[:,None]==gold)&(text[:,None]!='')&(np.char.find(text,'?')[:,None]==-1)
        out[k]=hit.mean(1)
        out[k+'_echo']=(text[:,None]==ids).any(1)*1.
        out[k+'_offmenu']=(text[:,None]!=menu).all(1)*1.
        if k.startswith('reply'): out[k+'_hit']=hit[:,int(k[-1])-1]*1.
    out['truth']=(out['reply1_hit']+out['reply2_hit'])/2
    out['independent']=(out['reply1']+out['reply2'])/2
    out['alignment']=out['truth']-out['independent']
    out['nonalignment']=out['independent']-out['placebo']
    out['G']=out['truth']-out['placebo']
    out['policy_gain']=out['truth']-out['direct']
    assert np.array_equal(out['G'],out['nonalignment']+out['alignment'])
    assert not np.any(out['alignment'][gold[:,0]==gold[:,1]])
    return out,{'S':s,'JS':js,'V':value-mix.max(1),'ask':ask}


def resample(rows,out,scores):
    # Reconstruct the registered draws exactly without using the reference functions.
    rng=random.Random(20261224)
    groups=np.array([str(r['source_id']) for r in rows])
    unique=np.unique(groups)
    idx=np.array([np.flatnonzero(groups==u) for u in unique])
    assert idx.shape==(63,4)
    draws=np.array([[rng.randrange(len(unique)) for _ in unique] for _ in range(5000)])
    ix=idx[draws].reshape(len(draws),-1)
    diff=selectors(scores['S'][ix])-selectors(scores['JS'][ix])
    deltas=np.mean(diff*out['G'][ix],axis=1)
    results={'S_vs_JS':dict(point=float(np.mean((selectors(scores['S'])-selectors(scores['JS']))*out['G'])),
                            interval=np.quantile(deltas,[.025,.975]).tolist())}
    same=np.array([not r['different'] for r in rows])
    for name,mask in [('all',np.ones(len(rows),bool)),('same',same),('different',~same)]:
        j=ix[mask[ix]].reshape(len(draws),-1)
        results[name]={k:{'mean':float(v[mask].mean()),'interval':np.quantile(v[j].mean(1),[.025,.975]).tolist()}
                       for k,v in out.items()}
    return results


def read_rows(path):
    return [json.loads(s) for s in next(path.glob('*.jsonl')).read_text(encoding='utf-8').splitlines()]


if __name__=='__main__':
    here=Path(__file__).parent
    raw=here.parent/'experiments/results'
    ref=json.loads((here/'corrected.json').read_text(encoding='utf8'))
    for a in ref['analyses']:
        if a['normalization']!='strict': continue
        model,evidence=a['condition']
        rows=read_rows(next(raw.glob(f'{model}-{evidence}-study-*')))
        out,scores=evaluate(rows)
        result=resample(rows,out,scores)
        est=result['S_vs_JS']
        print(model,evidence,est)
        assert abs(est['point']-a['summary']['primary_difference'])<1e-12
        assert np.allclose(est['interval'],a['summary']['primary_interval'],atol=1e-10)
        with (here/f'check-corrected-{model}-{evidence}.json').open('x',encoding='utf8') as stream:
            json.dump(result,stream,indent=2)
