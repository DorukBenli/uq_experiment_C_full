"""Half-budget topic-macro accounting. No inference or parameter fitting."""
import numpy as np

def grouping(keys):
    d={}
    for i,k in enumerate(keys):d.setdefault(k,[]).append(i)
    return [np.array(d[k],int) for k in sorted(d)]

def contexts(records):
    return grouping([(r['topic_id'],r['request'],r['q1'],r['a1'],r['q2'],tuple((o['id'],o['text']) for o in r['options'])) for r in records])

def share(x,groups):
    x=np.asarray(x,float);v=x.copy()
    for g in groups:
        if len(g)>1:v[g]=x[g].mean(0)
    return v

def weights(s,groups,rate=.5):
    assert 0<rate<=1
    s=np.asarray(s,float)
    assert np.isfinite(s).all()
    w=np.full(len(s),np.nan)
    for g in groups:
        budget=len(g)*rate
        x=s[g]; c=np.sort(x)[-int(np.ceil(budget))]
        w[g]=(x>c)+(x==c)*((budget-np.sum(x>c))/np.sum(x==c))
        assert abs(w[g].sum()-budget)<1.e-10
    assert np.isfinite(w).all()
    return w

def oracles(gain,topics,hist,rate=.5):
    g=np.asarray(gain)
    wo=weights(g,topics,rate)
    wc=weights(share(g,hist),topics,rate)
    for t in topics:
        assert (wo[t]@g[t])+1.e-10>=wc[t]@g[t]>=rate*sum(g[t])-1.e-10
    return wo,wc

class TopicStats:
    def __init__(self,t,draws=10000,seed=9421):
        self.groups=grouping(t);n=len(self.groups)
        self.mat=np.zeros((n,len(t)))
        for i,g in enumerate(self.groups):self.mat[i,g]=1/len(g)
        self.b=np.random.default_rng(seed).integers(0,n,(draws,n))
        self.reps=np.stack([np.bincount(x,minlength=n)/n for x in self.b])
    def ci(self,x,alpha=.05):
        m=self.mat@np.asarray(x,dtype=float)
        return (100*np.concatenate([np.atleast_1d(m.mean()),np.quantile(self.reps@m,[alpha/2,1-alpha/2])])).tolist()
    def avg(self,x):return float((self.mat@np.asarray(x,float)).mean())

def primary(t,df):
    a,b=[weights(df[k],t.groups) for k in ('B','H')]
    diff=a-b
    y=df['T_U'].to_numpy()
    m={k:diff*(y-df['D_'+k].to_numpy()) for k in 'URC'}
    l=m['R']-m['U']
    np.testing.assert_allclose(l,diff*(df['D_U'].to_numpy()-df['D_R'].to_numpy()),atol=1.e-12)
    z={k:t.ci(x,.05/3) for k,x in [('MU',m['U']),('MR',m['R']),('L',l)]}
    u,r,p=z.values()
    z['reversal']=bool((u[1]>0 and r[2]<0 and p[2]<0) or (u[2]<0 and r[1]>0 and p[1]>0))
    z['MC']=t.ci(m['C']);z['R_minus_C']=t.ci(m['R']-m['C'],.025)
    z['gain_interaction_RC']=t.ci((df.T_R-df.D_R)-(df.T_C-df.D_C),.025)
    z['switched_pp']=50*t.avg(abs(diff))
    z['distinct_topics']=sum(int(np.any(abs(diff[g])>1.e-10)) for g in t.groups)
    for k,x in list(m.items())+[('L',l)]:
        z[k+'_contributions']={label:dict(n=int(mask.sum()),points=100*t.avg(x*mask)) for label,mask in [('positive',x>0),('negative',x<0),('B_preferred',diff>0),('H_preferred',diff<0)]}
    return z

def selftest():
    import pandas as pd
    t=TopicStats([1,1,1,2,2],50)
    np.testing.assert_allclose(weights([1,0,0,3,3],t.groups),[1,.25,.25,.5,.5])
    x=np.array([1,-1,0,-1,-1])
    a,b=oracles(x,t.groups,grouping([1,1,2,3,4]))
    np.testing.assert_allclose(a,[1,0,.5,.5,.5])
    np.testing.assert_allclose(b,[.5]*5)
    assert abs(t.avg(a*x)+1/12)<1.e-10 and abs(t.avg(b*x)+.25)<1.e-10
    f=pd.DataFrame({'B':[1,0,0,1,0],'H':[0,1,1,0,1],'D_U':[0,1,1,0,1],'D_R':[1,0,0,1,0],'D_C':[0]*5,'T_U':[1]*5,'T_R':[1]*5,'T_C':[0]*5})
    assert primary(t,f)['reversal']
    print('Checks passed for tied ranks, odd topics, signed harm, both ceilings and paired reversal.')

if __name__=='__main__':selftest()
