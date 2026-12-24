#@title Compare gain and alignment probes trained on the development set only
_uqTransfer = uq4_install("transfer_table.py",r'''"""A second implementation of the three main out-of-sample probes for notebook verification."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import entr
from threadpoolctl import threadpool_limits


def data(folder,stats):
    df=stats.scored(folder)
    records=[json.loads(line) for line in next(folder.glob('*.jsonl')).read_text(encoding='utf8').splitlines()]
    with np.load(next(folder.glob('*.npz'))) as f:
        assert list(f['source_id'])==df.ID.tolist()
        assert list(f['dataset'])==df.archive.tolist()
        assert list(f['variant'])==[x['variant'] for x in records]
        h=f['hidden'].astype(np.float64)
    x,y=np.array([[r['p1'],r['p2']] for r in records]).T-.5
    menu=np.c_[df.entropy,df.ask,df.V,df.S-df.V,df.S,df.JS,abs(x-y),x*y<0,
               (abs(x)+abs(y))/2,np.minimum(abs(x),abs(y))]
    return df,menu,h


def center(tr,te):
    mean=tr.mean(0)
    scale=np.sqrt(max(1e-12,np.sum((tr-mean)**2)/len(tr)))
    return (tr-mean)/scale,(te-mean)/scale


def selection(score):
    lo=rankdata(-np.asarray(score),method='min')-1
    hi=rankdata(-np.asarray(score),method='max')
    return np.clip((len(score)*.5-lo)/(hi-lo),0,1)


@threadpool_limits.wrap(limits=1)
def fit(dev,held,stats):
    tr,m1,h1=data(dev,stats)
    te,m2,h2=data(held,stats)
    assert len(tr)==252 and len(te)==1608 and set(tr.ID).isdisjoint(te.ID)
    m1,m2=center(m1,m2)
    h1,h2=center(h1,h2)
    targets=tr[['gain','alignment']].to_numpy()
    mu=targets.mean(0)
    scores={'Random':np.ones(len(te)), 'JS':te.JS.to_numpy(), 'S':te.S.to_numpy()}
    for name,train,test in [('Menu',m1,m2),('Layer 16',h1,h2),
                            ('Both',np.c_[m1,h1]/np.sqrt(2),np.c_[m2,h2]/np.sqrt(2))]:
        # Multi-target ridge with a free intercept. No test-set centering or refitting.
        coef=train.T@np.linalg.solve(train@train.T+np.eye(len(tr)),targets-mu)
        prediction=test@coef+mu
        for i,target in enumerate(('gain','alignment')):
            scores[name+' / '+target]=prediction[:,i]
    scores['Observed gain oracle']=te.gain.to_numpy()
    scores['Observed alignment oracle']=te.alignment.to_numpy()
    result={}
    for label,s in scores.items():
        w=selection(s)
        assert abs(w.sum()-804)<1e-8
        result[label]=[100*(te.unresolved+w*te.gain).mean(),100*(w*te.alignment).mean()]
    return pd.DataFrame.from_dict(result,orient='index',columns=['Accuracy (%)','Allocated alignment (pp)'])


def transfer_table(standard,repeat,held,stats):
    frames={}
    for model in ('llama','qwen'):
        for label,dev,condition in [('Original',standard,'U'),('Repeated',repeat,'R')]:
            frames[model+' · '+label]=fit(dev[model,'full',False],held[model,False]/condition,stats)
    return pd.concat(frames,axis=1)
''')
_uqTSpec = _uqImport.spec_from_file_location("year_transfer",_uqTransfer)
uq4_transfer = _uqImport.module_from_spec(_uqTSpec)
_uqTSpec.loader.exec_module(uq4_transfer)
uq4_comparison = uq4_transfer.transfer_table(uq4_runs,uq4_repeat_runs,uq4_hold_runs,uq4_stats)
display(uq4_comparison.round(2))
