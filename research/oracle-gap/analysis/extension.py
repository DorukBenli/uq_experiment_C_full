"""Cross-reader priority scores and changes to the reader itself. Exploratory."""
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
import core, consensus
from probes import kernel,std_kernel,solve,mix
from evaluate import evaluate_scores
from allocation import contexts,grouping,weights,share,TopicStats

def stacked(df,h,peer,hist):
    # Candidate IDs align predictions, never enter the design matrix.
    x=share(df[list(core.SCALAR_SIGNALS)].to_numpy(),hist)
    hp=share(h,hist); gh=hp@hp.T
    features=share(np.column_stack([v for k,v in peer.items() if not k.startswith('helper_')]),hist)
    inexpensive=share(np.column_stack([df[k] for k in ('H','error','margin','order_JS')]+[peer['helper_error'],peer['helper_entropy']]),hist)
    y=(df.T_U-df.D_U).to_numpy(float)
    topics=df.topic_id.to_numpy()
    out={k:np.full(len(df),np.nan) for k in ['peer_ridge','peer_joint','helper_ridge']}
    for te in grouping(topics):
        tr=np.flatnonzero(topics!=topics[te[0]])
        jp=mix(kernel(gh,tr,te),std_kernel(x,tr,te))
        kp=std_kernel(features,tr,te)
        out['peer_ridge'][te]=solve(kp,y[tr])
        out['peer_joint'][te]=solve(mix(jp,kp),y[tr])
        out['helper_ridge'][te]=solve(std_kernel(inexpensive,tr,te),y[tr])
    assert all(np.isfinite(v).all() for v in out.values())
    return {k:share(v,hist) for k,v in out.items()}

def blend(records,by_model,action,cues):
    p=[]
    for i,r in enumerate(records):
        options=[o['id'] for o in r['options']]
        pool=[]
        for model,z in by_model.items():
            assert z[i]['option_ids']==options and r['id']==z[i]['id']
            for cue in cues:
                for orientation in ('f','r'):
                    v=np.asarray(z[i]['arms'][action+'_'+cue][orientation],float)
                    pool.append(v/v.sum())
        p.append(np.mean(pool,axis=0))
    correct=np.array([r['options'][core.action(v,[x['id'] for x in r['options']])]['id']==r['facet_id'] for r,v in zip(records,p)],float)
    entropy=np.array([core.H(v) for v in p])
    return correct,entropy

@threadpool_limits.wrap(limits=1)
def run(rows,by_model,frames,dirs):
    assert len(by_model)==6 and set(by_model)==set(frames)==set(dirs)
    hist=contexts(rows)
    t=TopicStats(frames['q3_4'].topic_id)
    report={};pred={}
    for m,frame in frames.items():
        with np.load(dirs[m]/'hidden.npz',allow_pickle=False) as z:
            assert list(z['ids'])==frame.id.tolist()
            peer=consensus.scores([dict(id=r['id'],options=r['options']) for r in rows],by_model,m)
            extra=stacked(frame,z['hidden'],peer,hist)
        new={**peer,**extra}
        pred[m]=pd.DataFrame(dict(id=frame.id,**new))
        fixed={k:frame[k].to_numpy() for k in ['H','error','scalar','joint','hidden','B','MI','ensemble_H']}
        table,pol=evaluate_scores(t,frame.D_U.to_numpy(float),frame.T_U.to_numpy(float),hist,{**fixed,**new})
        table['vs_joint']={k:t.ci(v-pol['joint']) for k,v in pol.items()}
        table['vs_error']={k:t.ci(v-pol['error']) for k,v in pol.items()}
        report[m]=table
    base=frames['q3_4']
    b,prior=evaluate_scores(t,base.D_U.to_numpy(float),base.T_U.to_numpy(float),hist,{'H':base.H.to_numpy()})
    out={'base':b}
    for cues in ('U','URC'):
        direct,entropy=blend(rows,by_model,'D',cues)
        truth,_=blend(rows,by_model,'T',cues)
        a,v=evaluate_scores(t,direct,truth,hist,{'H':entropy,'frozen_4B':base.H.to_numpy()})
        a['vs_base']={k:t.ci(vec-prior[k if k!='frozen_4B' else 'H']) for k,vec in v.items()}
        out[cues]=a
    return {'readers':report,'mixtures':out},pred
