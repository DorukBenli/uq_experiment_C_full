"""Prediction of held-out topic gains. No tuning on model outcomes."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits
from core import SCALAR_SIGNALS
from allocation import share, contexts, grouping

def kernel(g,train,test):
    # Center a raw Gram matrix with train moments only.
    fit=g[np.ix_(train,train)]
    out=g[np.ix_(test,train)]
    mu=fit.mean(axis=0,keepdims=True)
    gram=fit-mu-mu.T+mu.mean()
    cross=out-out.mean(axis=1,keepdims=True)-mu+mu.mean()
    scale=max(gram.diagonal().mean(),1e-12)
    return gram/scale,cross/scale

def std_kernel(x,tr,te):
    a=x[tr]; b=x[te]
    mu=a.mean(0);s=a.std(0);s[s<1e-12]=1.
    a=(a-mu)/s;b=(b-mu)/s
    gram=a@a.T;scale=max(gram.diagonal().mean(),1e-12)
    return gram/scale,b@a.T/scale

def lexical(docs,tr,te):
    vec=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True,dtype=np.float64)
    a=vec.fit_transform([docs[i] for i in tr])
    b=vec.transform([docs[i] for i in te])
    gram=(a@a.T).toarray(); out=(b@a.T).toarray()
    mu=gram.mean(axis=0,keepdims=True)
    gram=gram-mu-mu.T+mu.mean()
    scale=max(gram.diagonal().mean(),1e-12)
    cross=out-out.mean(axis=1,keepdims=True)-mu+mu.mean()
    return gram/scale,cross/scale

def solve(k,y):
    gram,out=k
    mu=y.mean(0)
    return out@np.linalg.solve(gram+np.eye(len(gram)),y-mu)+mu

def mix(a,b):return tuple(.5*(x+y) for x,y in zip(a,b))

@threadpool_limits.wrap(limits=1)
def crossfit(df,records,h,hq,lex_cache=None):
    hist=contexts(records);topic=df['topic_id'].to_numpy()
    assert len(df)==len(records)==len(h)==len(hq)
    assert list(df['id'])==[r['id'] for r in records]
    f=share(df[list(SCALAR_SIGNALS)].to_numpy(),hist)
    no_cue=[i for i,k in enumerate(SCALAR_SIGNALS) if not any(t in k for t in ('cue','hybrid','changed_order','ensemble'))]
    targets=np.stack([np.asarray(df.T_U-df.D_U),np.asarray(1-df.D_U),np.asarray(df.T_U-df.D_E)],axis=1).astype(float)
    docs=[' '.join([r[x] for x in ('request','q1','a1','q2')]+[o['text'] for o in r['options']]) for r in records]
    a,b=[share(z,hist) for z in (h,hq)]
    gh=a@a.T;gq=b@b.T
    n=len(df);pred={};seeds=[20261224,20261225,20261226]
    def put(k,v):
        if k not in pred:pred[k]=np.full(n,np.nan)
        assert np.isnan(pred[k][te]).all()
        pred[k][te]=v
    for i,te in enumerate(grouping(topic)):
        tr=np.flatnonzero(topic!=topic[te[0]])
        assert set(topic[te]).isdisjoint(topic[tr]) and len(te)+len(tr)==n
        ks=std_kernel(f,tr,te)
        kh=kernel(gh,tr,te)
        kq=kernel(gq,tr,te)
        joint=mix(ks,kh)
        y=targets[tr]
        shuffled=np.column_stack([np.random.default_rng(s+i).permutation(y[:,0]) for s in seeds])
        z=solve(joint,np.column_stack([y,shuffled]))
        for j,name in enumerate(['joint','joint_risk','joint_E']+['perm_'+str(s) for s in seeds]):put(name,z[:,j])
        put('scalar',solve(ks,y[:,0]))
        put('hidden',solve(kh,y[:,0]))
        put('joint_q',solve(mix(ks,kq),y[:,0]))
        put('without_cues',solve(mix(std_kernel(f[:,no_cue],tr,te),kh),y[:,0]))
        if lex_cache is None or i not in lex_cache:
            kl=lexical(docs,tr,te)
            if lex_cache is not None:lex_cache[i]=kl
        else:kl=lex_cache[i]
        put('lexical',solve(kl,y[:,0]))
    assert all(np.isfinite(x).all() for x in pred.values())
    return {k:share(v,hist) for k,v in pred.items()}
