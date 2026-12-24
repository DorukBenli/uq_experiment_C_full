"""Exploratory cross-fitted prediction and exact, finite-support SEA controls."""
from pathlib import Path
import json
import numpy as np
from scipy.special import entr
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits
from analyze import metrics, weights


def key(r):
    return r['source_id'], r['dataset'], tuple(r['candidate_years'])


def sea(a, b):
    """Axis 1 indexes frozen readers, axis 2 the two intents. Each has weight 1/2."""
    assert all(key(x) == key(y) and x['vocabulary'] == y['vocabulary'] for x,y in zip(a,b))
    p = np.array([[[r['p1'], r['p2']] for r in rows] for rows in (a,b)]).transpose(1,0,2)
    H = lambda x: entr(x) + entr(1-x)
    M = lambda x: np.maximum(x,1-x)
    yr, reader, mix = p.mean(1),p.mean(2),p.mean((1,2))
    res = H(p).mean((1,2))
    spec = H(reader).mean(1)-res
    epi = H(mix)-H(reader).mean(1)
    spec2 = H(mix)-H(yr).mean(1)
    within = H(yr).mean(1)-res
    assert np.allclose(res+spec+epi,H(mix)) and np.allclose(res+spec2+within,H(mix))
    # The binary closed form avoids machine-epsilon tie splitting.
    def binary_value(t):
        u,v=t[...,0]-.5,t[...,1]-.5
        return np.where(u*v<0,np.minimum(abs(u),abs(v)),0.)
    return {'spec_log_1':spec, 'reader_js':epi, 'residual_log':res, 'total_log':H(mix),
            'spec_log_2':spec2, 'reader_js_given_year':within,
            'spec_01_1':binary_value(p).mean(1),
            'spec_01_2':binary_value(yr)}


def lexical(rows, data):
    import re
    src = {}
    for name in ('situated','situated_counterfactual'):
        for r in json.loads((Path(data)/(name+'.json')).read_text(encoding='utf8')):
            src[key(r)] = '\n'.join(m['content'] for m in r['messages'][1:])
    return np.array([re.sub(r'(?m)^(\d{4}) \| .*$', r'\1 | [record unavailable]', src[key(r)])
                     if r['evidence']=='masked' else src[key(r)] for r in rows])


def kernel(x, train, test):
    tr, te = x[train], x[test]
    k, cross = tr @ tr.T, te @ tr.T
    if hasattr(k, 'toarray'):
        k,cross = k.toarray(),cross.toarray()
    center = k.mean(0)
    def centered(z):
        return z-z.mean(1,keepdims=True)-center[None,:]+center.mean()
    k, cross = centered(k), centered(cross)
    scale = max(np.diag(k).mean(),1e-12)
    return k/scale,cross/scale


@threadpool_limits.wrap(limits=1)
def run(rows, other, hidden, data):
    assert len(rows)==len(other)==len(hidden)==252
    assert len(set(map(key,rows)))==len(rows)
    ms = [metrics(r) for r in rows]
    scalars = np.array([[m[k] for k in ('entropy','ask','V','R','S','JS','TV','disagreement')]
                        +[np.mean([abs(r['p1']-.5),abs(r['p2']-.5)]),
                          min(abs(r['p1']-.5),abs(r['p2']-.5))] for m,r in zip(ms,rows)])
    y = np.array([[m['G'],m['G_direct'],m['G_align'],float(m['G']>0)] for m in ms])
    text = lexical(rows,data)
    groups = np.array([str(r['source_id']) for r in rows])
    assert len(set(groups)) == 63
    features = dict(menu='m', hidden='h', tfidf='t', menu_hidden='mh', menu_text='mt',
                    all_three='mht', shuffled='h')
    targets = ['G','G_direct','G_align','positive_G']
    scores = {}
    for seed in (20261224,20261225,20261226):
        rng=np.random.default_rng(seed)
        folds=np.array_split(rng.permutation(np.unique(groups)),5)
        preds={name:np.full_like(y,np.nan) for name in features}
        fold_ids=np.full(len(y),-1,dtype=int)
        for f, heldout in enumerate(folds):
            test=np.isin(groups,heldout)
            train=~test
            assert set(groups[train]).isdisjoint(groups[test])
            fold_ids[test]=f
            tf=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True)
            tf.fit(text[train])
            ix=dict(t=kernel(tf.transform(text),train,test),
                    m=kernel(scalars,train,test),h=kernel(hidden.astype(float),train,test))
            for name,blocks in features.items():
                k,cross=[sum(ix[b][j] for b in blocks)/len(blocks) for j in range(2)]
                target=y[train]
                if name=='shuffled':
                    target=rng.permutation(target,axis=0)
                center=target.mean(0)
                preds[name][test]=cross@np.linalg.solve(k+np.eye(len(k)),target-center)+center
        assert all(np.isfinite(p).all() for p in preds.values())
        scores[str(seed)]={**preds,'fold':fold_ids}
    ensemble=sea(rows,other)
    lines=[]
    by_seed={}
    def gains(pred):
        return [float(np.mean(np.array(weights(pred[:,j].tolist(),.5))*y[:,min(j,2) if j!=3 else 0]))
                for j in range(4)]
    for seed,pred in scores.items():
        by_seed[seed]={name:gains(pred[name]) for name in features}
    avg = {name:np.mean([s[name] for s in scores.values()],axis=0) for name in features}
    by_seed['mean_prediction']={name:gains(value) for name,value in avg.items()}
    by_seed['random']=(.5*y[:,[0,1,2,0]].mean(0)).tolist()
    by_seed['sea']={name:gains(np.repeat(value[:,None],4,axis=1)) for name,value in ensemble.items()}
    by_seed['columns'] = targets
    for i,r in enumerate(rows):
        lines.append(dict(key=key(r), scores={name:val[i].tolist() for name,val in avg.items()},
                          sea={name:float(val[i]) for name,val in ensemble.items()},
                          seeds={seed:{k:v[i].tolist() for k,v in values.items()} for seed,values in scores.items()}))
    return by_seed,lines


def load_arm(folder):
    folder=Path(folder)
    rows=[json.loads(s) for s in next(folder.glob('*.jsonl')).read_text(encoding='utf8').splitlines()]
    with np.load(next(folder.glob('*.npz'))) as array:
        for field in ['source_id','dataset','variant']:
            assert (array[field].astype(str)==[str(r[field]) for r in rows]).all()
        return rows,array['hidden']
