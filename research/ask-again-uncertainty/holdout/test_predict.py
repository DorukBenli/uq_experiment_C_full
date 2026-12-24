"""Exact ties, permutation checks, a training-only fit and recomputed held-out ranks."""
from predict import *
import unittest


class PredictorChecks(unittest.TestCase):
    def test_cluster_multiplicities(self):
        rng=np.random.default_rng(20261224)
        groups=np.repeat(np.arange(7),[3,4,3,3,4,2,1])
        scores=rng.integers(0,5,len(groups)).astype(float)
        y=rng.normal(size=(len(groups),3))
        c=rng.multinomial(7,[1/7]*7,size=200)
        got=allocated(scores,y,groups,c)
        for counts,actual in zip(c,got):
            sample=np.repeat(np.arange(len(y)),counts[groups])
            w=np.array(weights(scores[sample].tolist(),.5))
            np.testing.assert_allclose(actual,w@y[sample]/len(sample),atol=1e-12)

    def test_all_tied(self):
        counts=np.array([[1,1],[2,0],[0,2]])
        ix=np.array([0,0,1,1])
        y=np.arange(4.)[:,None]
        got=allocated(np.zeros(4),y,ix,counts).ravel()
        np.testing.assert_allclose(got,[.75,.25,1.25])

    def test_training_only(self):
        rng=np.random.default_rng(5)
        x=rng.normal(size=(13,5))
        z=rng.normal(size=(10,2))
        a,b=np.arange(10),np.arange(10,13)
        k,t=kernel(x,a,b)
        ref=t@np.linalg.solve(k+np.eye(len(a)),z-z.mean(0))+z.mean(0)
        f=x-x[a].mean(0)
        f/=np.sqrt(np.sum(f[a]**2)/len(a))
        primal=f[b]@np.linalg.solve(f[a].T@f[a]+np.eye(5),f[a].T@(z-z.mean(0)))+z.mean(0)
        np.testing.assert_allclose(ref,primal,atol=1e-12)
        x[-1]*=100
        k2,t2=kernel(x,a,b)
        np.testing.assert_allclose(k,k2)
        np.testing.assert_allclose(t[:-1],t2[:-1])

    def test_no_outcome_features(self):
        train,h=load_arm(next(raw.glob('llama-full-study-*')))
        masked=[{k:r[k] for k in ['p0','p1','p2','ask']} for r in train]
        np.testing.assert_array_equal(features(train),features(masked))


if __name__=='__main__': unittest.main()
