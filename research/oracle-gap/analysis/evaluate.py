"""End-to-end signed gain and allocation evaluation, using already-recorded choices."""
from pathlib import Path
import numpy as np, pandas as pd, json
from threadpoolctl import threadpool_limits
import core
from allocation import weights,oracles,contexts,grouping,share,TopicStats,primary
from probes import crossfit

def read(f):return [json.loads(l) for l in f.read_bytes().splitlines()]
def action_score(rows,results,arms,orders=('f','r')):
    out=[]
    for r,z in zip(rows,results,strict=True):
        ids=z['option_ids']
        vectors=[np.array(z['arms'][arm][o],float) for arm in arms for o in orders]
        v=np.mean([p/p.sum() for p in vectors],axis=0)
        out.append(int(ids[core.action(v,ids)]==r['facet_id']))
    return np.array(out,float)

def value(t,g,base,w):
    return t.ci(base+w*g)

def evaluate_scores(t,d,y,hist,scores,rate=.5,detail=True):
    g=y-d; wo,wc=oracles(g,t.groups,hist,rate)
    w={k:weights(s,t.groups,rate) for k,s in scores.items()}
    w.update(random=np.full(len(d),rate),oracle=wo,history=wc)
    policy={k:d+v*g for k,v in w.items()}
    p={k:t.avg(x)*100 for k,x in policy.items()}
    assert max(p.values())<=p['oracle']+1e-8
    result={'accuracy':p,'direct':100*t.avg(d),'ask':100*t.avg(y),'improved':int(sum(g>0)),'harmed':int(sum(g<0)),
            'delta_H':{},'delta_random':{},'regret':{},'recovery':{}}
    span=p['oracle']-p['random']
    for k,x in policy.items():
        if detail:
            result['delta_H'][k]=t.ci(x-policy['H'])
            result['delta_random'][k]=t.ci(x-policy['random'])
            result['regret'][k]=t.ci(policy['oracle']-x)
        result['recovery'][k]=100*(p[k]-p['random'])/span if span>1e-8 else None
    return result,policy

def heldout(rows,frame,results,folder,cache):
    with np.load(folder/'hidden.npz',allow_pickle=False) as h:
        assert list(h['ids'])==list(frame.id)
        direct,question=h['hidden'],h['hidden_q']
        assert len(direct)==len(rows) and direct.shape==question.shape and np.isfinite(direct).all() and np.isfinite(question).all()
        return crossfit(frame,rows,direct,question,cache)

@threadpool_limits.wrap(limits=1)
def calculate(rows,folder,cache=None):
    results=read(folder/'results.jsonl')
    df=core.build(rows,results)
    assert len(df)==450 and df.topic_id.nunique()==51
    t=TopicStats(df.topic_id)
    hist=contexts(rows)
    assert len(hist)==427
    for c in ('D_U','T_U','D_R','T_R','D_C','T_C'):
        np.testing.assert_array_equal(action_score(rows,results,[c]),df[c])
    tests=primary(t,df)
    learned=heldout(rows,df,results,folder,cache)
    scores={k:df[k].to_numpy(float) for k in core.SIGNALS};scores.update(learned)
    U=df.D_U.to_numpy(float);T=df.T_U.to_numpy(float)
    shared={k:share(v,hist) for k,v in scores.items()}
    shared_values,_=evaluate_scores(t,U,T,hist,shared,detail=False)
    assert max(v for k,v in shared_values['accuracy'].items() if k!='oracle')<=shared_values['accuracy']['history']+1e-8
    variations={k:float(abs(v-shared[k]).max()) for k,v in scores.items()}
    tests['zeros_B']=int(sum(df.B==0))
    arms={k:t.ci(df[k]) for k in ('D_U','D_R','D_C','D_E','T_U','T_R','T_C')}
    arms['T_E']=t.ci(action_score(rows,results,['T_U','T_R','T_C']))
    menus={}
    for k in core.ARMS:
        v=[z['arms'][k] for z in results]
        menus[k]={'mass_percentiles':np.percentile([r['mass_'+o] for r in v for o in 'fr'],[5,50,95]).tolist(),
                  'tokens':np.percentile([r['tokens_'+o] for r in v for o in 'fr'],[0,50,100]).tolist()}
    main,pm=evaluate_scores(t,U,T,hist,scores)
    out={'primary':tests,'arms':arms,'menus':menus,'history_sensitivity':shared_values['accuracy'],'max_score_deviation':variations,
         'policies':{'UU':main},'vs_UU':{},'vs_HUU':{},'gain':{},'regret_change':{},'vs_joint':{},'budget':{},'orientations':{}}
    keep=['H','B','joint','scalar','hidden','joint_E','joint_risk','MI','B_H','ensemble_H','error']
    restricted={k:scores[k] for k in keep}
    for d in 'URCE':
        for a in ('URCE' if d!='E' else 'UE'):
            key=d+a
            x=df['D_'+d].to_numpy(float)
            y=df['T_'+a].to_numpy(float) if a!='E' else action_score(rows,results,['T_U','T_R','T_C'])
            out['gain'][key]=t.ci(y-x)
            if key=='UU':continue
            vals,pol=evaluate_scores(t,x,y,hist,restricted,detail=key in ['RU','CU','EU','EE'])
            out['policies'][key]=vals
            out['vs_UU'][key]={k:t.ci(v-pm[k]) for k,v in pol.items()}
            out['vs_HUU'][key]={k:t.ci(v-pm['H']) for k,v in pol.items()}
            out['regret_change'][key]={k:t.ci(pol['oracle']-v-pm['oracle']+pm[k]) for k,v in pol.items()}
    for k,v in pm.items():out['vs_joint'][k]=t.ci(v-pm['joint'])
    for rate in (.1,.25,.5,.75,.9):
        vals,_=evaluate_scores(t,U,T,hist,restricted,rate,detail=False)
        out['budget'][str(rate)]=vals['accuracy']
    # Frozen selectors, outcomes in each orientation, including the separate D and T baselines.
    for order in ['f','r']:
        x,y=[action_score(rows,results,[k],[order]) for k in ('D_U','T_U')]
        out['orientations'][order]=evaluate_scores(t,x,y,hist,restricted,detail=False)[0]
    pred=df.assign(**learned)
    for k in ['B','H','joint','hidden','scalar']:pred['weight_'+k]=weights(scores[k],t.groups)
    return out,pred
