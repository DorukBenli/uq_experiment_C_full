"""Exploratory attribution of the spherical score to priors versus channel alignment."""
from extension import second,third,top,OUT,Replay,dump
from scores import unit,allocation
from spherical import gains
import numpy as np


def shuffle_s2(p,c,rng,rep=1000):
    # Lagrange identity, vectorized across random assignments of reply laws.
    z=c[rng.random((rep,len(p))).argsort(axis=1)]
    a,b=np.triu_indices(len(p),1)
    cross=(p[a]*p[b])[None,:,None]*(z[:,a]-z[:,b])
    j=p[None,:,None]*z
    pp=p@p
    den=pp*np.linalg.norm(j,axis=1)+np.sqrt(pp)*(j*p[None,:,None]).sum(axis=1)
    return np.divide((cross**2).sum(axis=1),den,out=np.zeros_like(den),where=den>0).sum(axis=1)


def run(model,turn):
    rows=list((second if turn==2 else third)(model))
    rng=np.random.default_rng(1337)
    ts,pre,post,s2,risk,flat,perms=[],[],[],[],[],[],[]
    for x,old,new,ch in rows:
        ts.append(x['topic_id'])
        pre.append(float(top(old)==x['facet_id']))
        post.append(float(top(new)==x['facet_id']))
        p=unit(list(old.values()))
        c=unit(ch).mean(axis=1)
        a,b=np.triu_indices(len(p),1)
        # Exact risk in a hypothetical reveal/erasure channel up to a constant.
        risk.append(2*(p[a]*p[b]).sum()/(1+np.linalg.norm(p)))
        s2.append(gains(p,c)[1])
        flat.append(gains(np.ones_like(p),c)[1])
        perms.append(shuffle_s2(p,c,rng))
    replay=Replay(np.array(ts),np.array(pre),np.array(post))
    s=np.array(perms).T
    w=np.zeros_like(s)
    for ix in replay.groups:
        v=s[:,ix]
        k=len(ix)/2
        cut=np.sort(v,axis=1)[:,[-int(np.ceil(k))]]
        a,e=v>cut,v==cut
        w[:,ix]=a+e*((k-a.sum(1))/e.sum(1))[:,None]
    assert np.allclose(w@replay.members.T,.5*replay.members.sum(1))
    v=allocation(s2,replay.groups)
    result={}
    for name,u in [('prior_only',allocation(risk,replay.groups)),('uniform_prior',allocation(flat,replay.groups)),
                   ('shuffled',w.mean(axis=0))]:
        result[name]=dict(value=replay.summary(replay.pre+u*replay.d),
                          spherical_minus_control=replay.summary((v-u)*replay.d),
                          fraction_of_budget_reassigned=np.abs(v-u).sum()/len(v),
                          residual=replay.summary((u-replay.matched(u))*replay.d))
    return result


if __name__=='__main__':
    out={f'{m}_turn{t}':run(m,t) for m in ('qwen','llama') for t in (2,3)}
    dump(OUT/'spherical-controls.json',out)
    for k,d in out.items():
        print(k,[(n,round(v['value']['mean']*100,3),v['spherical_minus_control']) for n,v in d.items()])
