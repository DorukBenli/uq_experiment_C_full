"""Nonnegative, cancellation-resistant decision and spherical information gains."""
import numpy as np
from scores import unit


def gains(p,c):
    p,c = unit(p),unit(c)
    j=p[:,None]*c
    k=int(p.argmax())
    exact=(j.max(axis=0)-j[k]).sum()
    # Lagrange's identity avoids subtracting nearly equal L2 norms.
    a,b=np.triu_indices(len(p),1)
    cross=(p[a]*p[b])[:,None]*(c[a]-c[b])
    pp=p@p
    denom=pp*np.linalg.norm(j,axis=0)+np.sqrt(pp)*(p@j)
    s=np.divide((cross**2).sum(axis=0),denom,out=np.zeros_like(denom),where=denom>0).sum()
    direct=np.linalg.norm(j,axis=0).sum()-np.sqrt(pp)
    assert abs(direct-s)<1.e-12
    assert 0<=s<=1-np.sqrt(pp)+1.e-12
    return float(exact),float(s)


def entropy_tiebreak(b,h):
    """Dense rank of (B, H if B==0 else 0). Retain exact ties elsewhere."""
    key=[(x,y if x==0 else 0.) for x,y in zip(b,h)]
    ranks={val:i for i,val in enumerate(sorted(set(key)))}
    return np.array([ranks[k] for k in key],dtype=float)


def tests():
    assert gains([.9,.1],[[.6,.4],[.4,.6]])[0]==0
    assert gains([.9,.1],[[.6,.4],[.4,.6]])[1]>0
    assert gains([.9,.1],[[.6,.4],[.6,.4]])==(0.,0.)
    assert gains([1.,1.e-16],[[.6,.4],[.4,.6]])[1]>0
    assert np.allclose(gains([.5,.5],[[1,0,0],[0,1,0]]),[.5,1-2**-.5])
    assert np.array_equal(entropy_tiebreak([0,0,1,1],[.3,.1,.1,.9]),[1,0,2,2])
    rng=np.random.default_rng(567)
    for n in range(2,9):
        for _ in range(100):
            p=rng.dirichlet(np.ones(n))
            c=rng.dirichlet(np.ones(3),size=n)
            s=gains(p,c)
            assert np.allclose(s,gains(p[::-1],c[::-1,::-1]),atol=1.e-15)
            assert np.all(np.array(gains(p,np.c_[c[:,0],c[:,1:].sum(axis=1)]))<=np.array(s)+1.e-14)
    print("Spherical and decision-gain checks passed.")


if __name__=='__main__':
    tests()
