"""Leave-one-topic-out prior calibration. No reply outcomes in the fitting loss."""
import sys
import csv
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import brentq
from extension import second,third,top,OUT,Replay,dump
from scores import unit,allocation,H
from spherical import gains


def threshold(p,c):
    # All priors and positive channel entries are from the supplied probability arrays.
    p,c=unit(p),unit(c)
    k=p.argmax()
    vals=[]
    for i in np.flatnonzero(p>0):
        for a,b in zip(c[i],c[k]):
            if a<=b:
                continue
            if b==0 or p[i]==p[k]:
                return 0.
            vals.append((np.log(p[k])-np.log(p[i]))/(np.log(a)-np.log(b)))
    return min(vals,default=np.inf)


def fit(logp,y):
    # beta=1/T. The derivative of the multiclass log loss is monotone in beta.
    def derivative(beta):
        w=np.exp(beta*logp-logsumexp(beta*logp,axis=1,keepdims=True))
        return ((w*logp).sum(axis=1)-logp[np.arange(len(y)),y]).mean()
    if derivative(1.)<=0: return 1.
    if derivative(.01)>=0: return 100.
    return 1/brentq(derivative,.01,1.,xtol=1e-13)


def run(model,turn):
    rows=list((second if turn==2 else third)(model))
    t=np.array([x['topic_id'] for x,a,b,ch in rows])
    pre=np.array([float(top(a)==x['facet_id']) for x,a,b,ch in rows])
    post=np.array([float(top(b)==x['facet_id']) for x,a,b,ch in rows])
    p=[unit(list(a.values())) for x,a,b,ch in rows]
    c=[unit(ch).mean(axis=1) for x,a,b,ch in rows]
    y=np.array([list(a).index(x['facet_id']) for x,a,b,ch in rows])
    assert all(np.min(q)>0 for q in p)
    # Ragged menus. A -1e6 padded logit has zero mass at every allowed temperature.
    logp=np.full((len(p),max(map(len,p))),-1.e6)
    for i,q in enumerate(p):
        logp[i,:len(q)]=np.log(q)
    r=Replay(t,pre,post)
    temp=np.zeros(len(p))
    for ix in r.groups:
        train=t!=t[ix[0]]
        assert not train[ix].any()
        temp[ix]=fit(logp[train],y[train])
    calibrated=[unit(q**(1/a)) for q,a in zip(p,temp)]
    tau=np.array([threshold(q,h) for q,h in zip(p,c)])
    d=post-pre
    summary=r.summary
    report=dict(n=len(p),fit_by_group={k:temp[t==k][0] for k in sorted(set(t))},
                critical_le_1=int((tau<=1).sum()),infinite=int(np.isinf(tau).sum()))
    def stats(probs,a):
        z=np.array([gains(q,h)[0] for q,h in zip(probs,c)])
        assert np.array_equal(z>0,a>tau)
        s=np.where(z<1e-12,0,z)
        ent=np.array([H(v) for v in probs])
        nll=np.array([-np.log(u[i]) for u,i in zip(probs,y)])
        risk=np.array([1-q.max() for q in probs])
        w=allocation(s,r.groups)
        e=allocation(ent,r.groups)
        return dict(nll=summary(nll),mean_nll=nll.mean(),estimated_error=risk.mean(),
                    zeros=int((s==0).sum()),no_floor_zeros=int((z==0).sum()),B=summary(pre+w*d),
                    entropy=summary(pre+e*d),B_minus_H=summary((w-e)*d),
                    residual=summary((w-r.matched(w))*d)),s,nll,w,e
    assert all(q.argmax()==u.argmax() for q,u in zip(p,calibrated))
    raw,b,nll,w,e=stats(p,np.ones(len(temp)))
    adj,b2,nll2,w2,e2=stats(calibrated,temp)
    depth=np.array(list(report['fit_by_group'].values()))
    report.update(raw=raw,calibrated=adj,range_T=[depth.min(),np.median(depth),depth.max()],
            nll_change=summary(nll2-nll),B_change=summary((w2-w)*d),
            entropy_change=summary((e2-e)*d),B_new_minus_H_old=summary((w2-e)*d),
            recovered=int(((b==0)&(b2>0)).sum()),recovered_repairs=int(((b==0)&(b2>0)&(d>0)).sum()),
            lost=int(((b>0)&(b2==0)).sum()),fold_at_upper=int((depth==100).sum()),
            fold_at_lower=int((depth==1).sum()))
    with (OUT/f'{model}-turn{turn}-temperature.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(['id','topic','T','T_star','B','B_cal','nll','nll_cal','w','w_cal'])
        writer.writerows(zip([x['id'] for x,a,b,ch in rows],t,temp,tau,b,b2,nll,nll2,w,w2))
    return report


if __name__=='__main__':
    assert threshold([.5,.5],[[.2,.8],[.2,.8]])==np.inf
    assert threshold([.7,.3],[[1,0],[0,1]])==0
    assert threshold([1,0],[[1,0],[0,1]])==np.inf
    assert abs(threshold([.9,.1],[[.6,.4],[.4,.6]])-np.log(9)/np.log(1.5))<1e-10
    out={f'{m}_turn{k}':run(m,k) for m in ('qwen','llama') for k in (2,3)}
    dump(OUT/'temperature.json',out)
    for name,d in out.items():
        print(name,d['range_T'],d['raw']['zeros'],d['calibrated']['zeros'],d['nll_change'],d['B_change'],d['B_new_minus_H_old'])
