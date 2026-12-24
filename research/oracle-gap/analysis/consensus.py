"""Cross-reader pre-reply scores; no fitting, gold, or realized reply inputs.

scores(rows, results_by_model, target) returns score-name -> float ndarray.
All f/r probabilities are canonical option/category order. The target reader's
Y/N are hypothetical literal replies; other responses use its D_U action.
"""
import math
import re
import numpy as np

PEER_SIGNALS=('peer_error','peer_entropy','cross_JS','pooled_entropy','peer_action_disagreement',
              'peer_B','peer_G','peer_channel_B','peer_channel_G','peer_worst_cue_error','peer_mean_cue_error')
HELPER_SIGNALS=('helper_error','helper_entropy','helper_B','helper_G','helper_worst_cue_error','helper_mean_cue_error')


def _distribution(x,n,context):
    if not isinstance(x,dict):raise ValueError(context+' requires object')
    values=[]
    for k in ('f','r'):
        v=x.get(k)
        if not isinstance(v,(list,tuple)) or len(v)!=n or any(isinstance(t,bool) or not isinstance(t,(int,float,np.integer,np.floating)) for t in v):raise ValueError(context+' invalid '+k)
        p=np.asarray(v,dtype=float)
        if not np.isfinite(p).all() or (p<0).any() or (p>1+1e-5).any() or abs(float(p.sum())-1)>1e-5:raise ValueError(context+' invalid '+k+' distribution')
        values.append(p/p.sum())
    for k in ('mass_f','mass_r'):
        v=x.get(k)
        if isinstance(v,bool) or not isinstance(v,(int,float,np.integer,np.floating)) or not math.isfinite(float(v)) or not 0<float(v)<=1.00002: raise ValueError(context+' invalid '+k)
    return (values[0]+values[1])/2


def _entropy(p):
    z=p[p>0];return float(-z@np.log(z))


def _js(ps):
    return max(0.,_entropy(np.mean(ps,axis=0))-sum(map(_entropy,ps))/len(ps))


def _argmax(p,ids):return min(range(len(ids)),key=lambda i:(-p[i],str(ids[i])))


def _channel(row,n,label):
    c=row.get('channel')
    if not isinstance(c,list) or len(c)!=n:raise ValueError(label+' bad channel length')
    return np.stack([_distribution(item,3,label+' channel') for item in c])


def _potential(prior,c,acts):
    j=prior[:,None]*c
    # B is the same optimal-before/optimal-after Bayes gain as the base study.
    b=float(j.max(axis=0).sum()-prior.max())
    if b < -1e-10:raise ValueError('invalid negative Bayes gain')
    b=0. if b<1e-12 else b
    # G evaluates target actions under peer belief, retaining target D_U on other.
    # Its comparison is the target's direct action, not the peer-optimal action.
    g=float(sum(j[acts[k],k] for k in range(3))-prior[acts[2]])
    if abs(g)<1e-12:g=0.
    return b,g


def _identity(name):
    # Recognize all pinned aliases as well as their canonical model IDs.
    aliases={'q3_06':'q3_06','q3_17':'q3_17','q3_4':'q3_4','q3_8':'q3_8',
             'q25_7':'q25_7','llama_8':'llama_8'}
    text=name.casefold()
    if text in aliases:return aliases[text]
    patterns=((r'qwen3[-_]?0\.6b','q3_06'),(r'qwen3[-_]?1\.7b','q3_17'),
              (r'qwen3[-_]?4b','q3_4'),(r'qwen3[-_]?8b','q3_8'),
              (r'qwen2\.5[-_]?7b','q25_7'),(r'llama[-_]?3\.1[-_]?8b','llama_8'))
    for pat,identity in patterns:
        if re.search(pat,text):return identity
    return text


def _helper(model_names,target):
    identities=[_identity(name) for name in model_names]
    if len(set(identities))!=len(identities):raise ValueError('duplicate model aliases')
    desired='q3_17' if _identity(target)=='q3_06' else 'q3_06'
    matches=[name for name in model_names if name!=target and _identity(name)==desired]
    return matches[0] if matches else None


def scores(rows,results_by_model,target):
    if not isinstance(rows,list) or not rows or not isinstance(results_by_model,dict) or target not in results_by_model:raise ValueError('nonempty rows and target model required')
    if any(not isinstance(k,str) or not k for k in results_by_model):raise ValueError('invalid model label')
    names=sorted(results_by_model);peers=[name for name in names if name!=target]
    if not peers:raise ValueError('at least one independent peer required')
    if any(not isinstance(results_by_model[name],list) or len(results_by_model[name])!=len(rows) for name in names):raise ValueError('misaligned model lengths')
    helper=_helper(names,target)
    fields=list(PEER_SIGNALS)+(list(HELPER_SIGNALS) if helper is not None else [])
    out={k:[] for k in fields};seen=set()
    for i,row in enumerate(rows):
        if not isinstance(row,dict) or not isinstance(row.get('id'),str) or not row['id'] or row['id'] in seen:raise ValueError('missing or duplicate ID')
        seen.add(row['id']);options=row.get('options')
        if not isinstance(options,list) or len(options)<2 or any(not isinstance(o,dict) or not isinstance(o.get('id'),str) or not o['id'] for o in options):raise ValueError('invalid options')
        ids=[x['id'] for x in options]
        if len(set(ids))!=len(ids):raise ValueError('duplicate option ID')
        direct={};channels={}
        for name in names:
            x=results_by_model[name][i]
            if not isinstance(x,dict) or x.get('id')!=row['id'] or x.get('option_ids')!=ids:raise ValueError('model row or option order mismatch')
            arms=x.get('arms')
            if not isinstance(arms,dict) or 'D_U' not in arms:raise ValueError('missing D_U')
            direct[name]=_distribution(arms['D_U'],len(ids),name+' D_U')
            channels[name]=_channel(x,len(ids),name)
        target_arms=results_by_model[target][i]['arms']
        if any(k not in target_arms for k in ('D_R','D_C','Y','N')):raise ValueError('missing target pre-reply arm')
        target_direct=direct[target]
        cue=[target_direct]+[_distribution(target_arms[k],len(ids),target+' '+k) for k in ('D_R','D_C')]
        cue_actions=[_argmax(p,ids) for p in cue]
        yes,no=[_argmax(_distribution(target_arms[k],len(ids),target+' '+k),ids) for k in ('Y','N')]
        acts=(yes,no,cue_actions[0]);peer_belief=np.mean([direct[k] for k in peers],axis=0)
        b,g=_potential(peer_belief,channels[target],acts)
        b_peer,g_peer=_potential(peer_belief,np.mean([channels[k] for k in peers],axis=0),acts)
        errors=[1-peer_belief[a] for a in cue_actions]
        values={'peer_error':errors[0],'peer_entropy':_entropy(peer_belief),
                'cross_JS':_js([direct[k] for k in names]),'pooled_entropy':_entropy(np.mean([direct[k] for k in names],axis=0)),
                'peer_action_disagreement':sum(_argmax(direct[k],ids)!=acts[2] for k in peers)/len(peers),
                'peer_B':b,'peer_G':g,'peer_channel_B':b_peer,'peer_channel_G':g_peer,
                'peer_worst_cue_error':max(errors),'peer_mean_cue_error':sum(errors)/len(errors)}
        if helper is not None:
            h=direct[helper]; hb,hg=_potential(h,channels[target],acts);he=[1-h[a] for a in cue_actions]
            values.update(helper_error=he[0],helper_entropy=_entropy(h),helper_B=hb,helper_G=hg,
                          helper_worst_cue_error=max(he),helper_mean_cue_error=sum(he)/len(he))
        if not all(math.isfinite(float(v)) for v in values.values()):raise ValueError('nonfinite output')
        for k in fields:out[k].append(float(values[k]))
    return {k:np.asarray(v,dtype=float) for k,v in out.items()}
