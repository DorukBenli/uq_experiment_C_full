"""Pre-reply scores and strict response labels for ClariQ replay.

Importable standalone on CPU / Colab: build(records, results) -> DataFrame.
All order-specific probability vectors in results are already canonicalized.
Y/N are hypothetical literal answers, not the observed answer. D_R/D_C
confidence scores are hybrids: their Y/N forecasts use the U instruction.
B_H is an exact order-preserving dense rank of the lexicographic pair (B,H).
No score consumes T_* output or a gold option.
"""
import math
import numpy as np
import pandas as pd

ARMS=('D_U','D_R','D_C','Q','T_U','T_R','T_C','Y','N')
PRE_ARMS=('D_U','D_R','D_C','Q','Y','N')
SIGNALS=('H','B','MI','G','error','gini','spherical','margin','channel_H','channel_cond_H',
         'B_H','order_JS','cue_JS_R','cue_JS_C','cue_JS_RC','cue_JS3',
         'changed_cue_actions','changed_order_actions','cue_TV_R','cue_TV_C',
         'ensemble_H','Q_H','Q_shift','Q_error',
         'ask_confidence_U','ask_confidence_R_hybrid','ask_confidence_C_hybrid')
# Ridge scalar block excludes the ordinal lexicographic baseline.
SCALAR_SIGNALS=tuple(x for x in SIGNALS if x!='B_H')


def _prob(v,n,where):
    if not isinstance(v,(list,tuple)) or len(v)!=n: raise ValueError(where+': wrong vector length')
    if any(isinstance(x,bool) or not isinstance(x,(int,float,np.integer,np.floating)) for x in v): raise ValueError(where+': nonnumeric vector')
    a=np.asarray(v,dtype=float)
    if not np.isfinite(a).all() or (a<0).any() or (a>1+1e-5).any() or abs(float(a.sum())-1)>1e-5: raise ValueError(where+': invalid normalized distribution')
    return a/a.sum()


def _mass(v,where):
    if isinstance(v,bool) or not isinstance(v,(int,float,np.integer,np.floating)) or not math.isfinite(float(v)) or not 0<float(v)<=1.00002:
        raise ValueError(where+': invalid menu mass')


def _two(x,n,where):
    if not isinstance(x,dict): raise ValueError(where+': expected object')
    for k in ('f','r','mass_f','mass_r'):
        if k not in x: raise ValueError(where+': missing '+k)
    _mass(x['mass_f'],where+'.mass_f');_mass(x['mass_r'],where+'.mass_r')
    return _prob(x['f'],n,where+'.f'),_prob(x['r'],n,where+'.r')


def H(p):
    a=np.asarray(p,dtype=float); z=a[a>0]
    return float(-np.dot(z,np.log(z)))


def js(*ps):
    p=np.asarray(ps,dtype=float)
    v=H(p.mean(axis=0))-sum(H(x) for x in p)/len(p)
    return max(0.0,float(v))


def tv(a,b): return float(np.abs(a-b).sum()/2)


def action(p,ids):
    # Python tuple comparison implements exact probability ties by string ID.
    return min(range(len(ids)),key=lambda i:(-p[i],str(ids[i])))


def _clean_nonnegative(x):
    if x < -1e-10: raise ValueError('negative information beyond tolerance')
    return 0.0 if x < 1e-12 else float(x)


def _bounded(value):
    return 0.0 if abs(value)<1e-12 else float(value)


def score_pre(ids,arms,channel):
    """Score only explicitly allowed pre-reply inputs; no targets or gold accepted."""
    if set(arms)!=set(PRE_ARMS): raise ValueError('pre-reply arm set mismatch')
    n=len(ids); avg={k:(arms[k][0]+arms[k][1])/2 for k in PRE_ARMS}
    p=avg['D_U']; c=channel; joint=p[:,None]*c; m=joint.sum(axis=0)
    current=action(p,ids); actions=[action(avg['Y'],ids),action(avg['N'],ids),current]
    b=_clean_nonnegative(joint.max(axis=0).sum()-p.max())
    g=_bounded(sum(joint[actions[j],j] for j in range(3))-p.max())
    if g>b+1e-10: raise ValueError('reader gain exceeds optimal gain')
    mi=_clean_nonnegative(H(m)-sum(p[i]*H(c[i]) for i in range(n)))
    # Cancellation-resistant q=2 spherical information gain (Lagrange identity).
    ii,jj=np.triu_indices(n,1)
    cross=(p[ii]*p[jj])[:,None]*(c[ii]-c[jj])
    pp=float(p@p)
    denom=pp*np.linalg.norm(joint,axis=0)+np.sqrt(pp)*(p@joint)
    spherical=float(np.divide((cross**2).sum(axis=0),denom,out=np.zeros_like(denom),where=denom>0).sum())
    pu,pr,pc=avg['D_U'],avg['D_R'],avg['D_C'];pq=avg['Q']
    pred=action(pu,ids); s=np.sort(pu); ensemble=(pu+pr+pc)/3
    def confidence(prior):
        reply=prior@c
        # Hypothetical Y/N distributions are always from the U instruction.
        return _bounded(reply[0]*avg['Y'].max()+reply[1]*avg['N'].max()+reply[2]*prior.max()-prior.max())
    out={'H':H(p),'B':b,'MI':mi,'G':g,'error':float(1-p.max()),
         'gini':float(1-np.dot(p,p)),'spherical':spherical,'margin':float(s[-2]-s[-1]),
         'channel_H':H(m),'channel_cond_H':sum(p[i]*H(c[i]) for i in range(n)),
         'order_JS':js(*arms['D_U']),'cue_JS_R':js(pu,pr),'cue_JS_C':js(pu,pc),'cue_JS_RC':js(pr,pc),
         'cue_JS3':js(pu,pr,pc),
         'changed_cue_actions':int(action(pr,ids)!=pred)+int(action(pc,ids)!=pred),
         'changed_order_actions':sum(action(arms[k][0],ids)!=action(arms[k][1],ids) for k in ('D_U','D_R','D_C')),
         'cue_TV_R':tv(pu,pr),'cue_TV_C':tv(pu,pc),'ensemble_H':H(ensemble),
         'Q_H':H(pq),'Q_shift':tv(pu,pq),'Q_error':float(1-pq.max()),
         'ask_confidence_U':confidence(pu),'ask_confidence_R_hybrid':confidence(pr),
         'ask_confidence_C_hybrid':confidence(pc)}
    if any(not math.isfinite(float(x)) for x in out.values()):raise ValueError('nonfinite feature')
    return out


def build(rows,results):
    """Validate aligned records/results; return labels and pre-reply scores.

    A result row contains id, option_ids, arms, and channel with one canonical
    yes/no/other pair of distributions per option. All f/r arrays are canonical,
    not display-order arrays. Empty input, duplicates and missing data are errors.
    """
    if not isinstance(rows,list) or not isinstance(results,list) or not rows or len(rows)!=len(results): raise ValueError('rows and results must be aligned nonempty lists')
    seen=set();table=[]
    for row,result in zip(rows,results):
        if not isinstance(row,dict) or not isinstance(result,dict): raise ValueError('each row must be an object')
        if not isinstance(row.get('id'),str) or not row['id'] or row['id']!=result.get('id') or row['id'] in seen: raise ValueError('missing, mismatched, or duplicate ID')
        seen.add(row['id'])
        if 'topic_id' not in row or row['topic_id'] is None or 'facet_id' not in row: raise ValueError('missing topic or gold facet')
        opts=row.get('options')
        if not isinstance(opts,list) or len(opts)<2 or any(not isinstance(o,dict) or not isinstance(o.get('id'),str) or not o['id'] or not isinstance(o.get('text'),str) for o in opts): raise ValueError('invalid options')
        ids=[o['id'] for o in opts]
        if len(set(ids))!=len(ids) or result.get('option_ids')!=ids or row['facet_id'] not in ids: raise ValueError('option IDs, order or gold mismatch')
        aa=result.get('arms')
        if not isinstance(aa,dict) or any(k not in aa for k in ARMS): raise ValueError('missing arm')
        checked={k:_two(aa[k],len(ids),row['id']+'.'+k) for k in ARMS}
        channels=result.get('channel')
        if not isinstance(channels,list) or len(channels)!=len(ids): raise ValueError('channel-option count mismatch')
        channel=np.stack([sum(_two(x,3,row['id']+'.channel['+str(i)+']'))/2 for i,x in enumerate(channels)])
        # This projection is the only input accepted by the feature function.
        feats=score_pre(ids,{k:checked[k] for k in PRE_ARMS},channel)
        values={'id':row['id'],'topic_id':row['topic_id']}
        for name in ('D_U','D_R','D_C','T_U','T_R','T_C'):
            p=sum(checked[name])/2
            values[name]=int(ids[action(p,ids)]==row['facet_id'])
        ens=sum(sum(checked[k])/2 for k in ('D_U','D_R','D_C'))/3
        values['D_E']=int(ids[action(ens,ids)]==row['facet_id'])
        values['D_ensemble']=values['D_E']
        values.update(feats);table.append(values)
    frame=pd.DataFrame(table)
    # Dense ranks encode exact tuple ordering without numeric epsilon tie-breaking.
    pairs=list(zip(frame['B'].tolist(),frame['H'].tolist()))
    ranks={pair:i for i,pair in enumerate(sorted(set(pairs)))}
    frame['B_H']=[ranks[pair] for pair in pairs]
    return frame[['id','topic_id','D_U','D_R','D_C','D_E','D_ensemble','T_U','T_R','T_C',*SIGNALS]]
