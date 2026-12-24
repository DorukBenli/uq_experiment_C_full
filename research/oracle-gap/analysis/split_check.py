"""Retrospective partition sensitivity for the depth comparison. No tuning."""
from pathlib import Path
import json,sys
import pandas as pd, numpy as np
from threadpoolctl import threadpool_limits
from batch import MODELS,locate,dump
from core import SCALAR_SIGNALS
from allocation import TopicStats,contexts
from frontier import _predict,_probabilities
from evaluate import read

@threadpool_limits.wrap(limits=1)
def run(raw,source,study):
    rows=read(source);keep=np.array([bool(r['q3'] and r['a3']) for r in rows])
    subset=[r for i,r in enumerate(rows) if keep[i]]
    hist=contexts(subset);t=TopicStats([r['topic_id'] for r in subset],10000,9421)
    summaries={}
    for m in MODELS:
        z=pd.read_csv(study/'main'/(m+'.csv'),dtype={'topic_id':str},float_precision='round_trip').loc[keep].reset_index(drop=True)
        a=pd.read_csv(study/'turns'/(m+'-allocations.csv'),dtype={'topic_id':str},float_precision='round_trip')
        assert list(a.id)==list(z.id)==[r['id'] for r in subset]
        with np.load(locate(raw,m+'-full-*/outputs')/'hidden.npz') as archive:hidden=archive['hidden'][keep]
        v=a[['D_U','T_U','third']].to_numpy(float);results={}
        for s in range(20261224,20261234):
            folds=[np.concatenate([t.groups[j] for j in tr]) for tr in np.array_split(np.random.default_rng(s).permutation(len(t.groups)),5)]
            pred=_predict(z,hidden,folds,hist,v[:,2])
            one,two=[_probabilities(pred[:,0],pred[:,1],t.groups,hist,'history',k) for k in [False,True]]
            delta=t.avg(((two-one)*v).sum(1))*100
            results[str(s)]=dict(one=100*t.avg((one*v).sum(1)),two=100*t.avg((two*v).sum(1)),difference=delta,spend=t.avg(two[:,1]+2*two[:,2]))
        summaries[m]=results
        u=[r['difference'] for r in results.values()]
        print(m,'range and median (pp)',np.round([min(u),np.median(u),max(u)],3),'positive',sum(a>0 for a in u))
    dump(study/'turns/splits.json',summaries)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
