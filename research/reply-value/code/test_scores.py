import unittest
import numpy as np
from scores import unit, decision, gain, allocation


class Properties(unittest.TestCase):
    def test_no_change(self):
        x = decision([.9,.1], [[.6,.4],[.4,.6]], [0,0])
        self.assertEqual(x['B'],0)
        self.assertGreater(x['MI'],0)
        self.assertEqual(x['G'],0)
        self.assertAlmostEqual(decision([.5,.5], [[.6,.4],[.4,.6]])['B'], .1)

    def test_extremes(self):
        self.assertEqual(decision([.4,.6], [[.1,.9],[.1,.9]])['B'],0)
        x = decision([.4,.6],np.eye(2),[1,0])
        self.assertAlmostEqual(x['B'],.4)
        self.assertAlmostEqual(x['G'],-.6)
        self.assertEqual(decision([1.,0],[[0,1,0],[1,0,0]])['B'],0)

    def test_random(self):
        rng = np.random.default_rng(5561)
        for n in range(2,9):
            for _ in range(80):
                p = rng.dirichlet(np.ones(n))
                c,d = rng.dirichlet(np.ones(3),size=(2,n))
                r = rng.integers(n,size=3)
                x = decision(p,c,r)
                self.assertAlmostEqual(x['B'],gain(p,c[:,::-1]))
                self.assertAlmostEqual(x['B'],gain(p[::-1],c[::-1]))
                self.assertLessEqual(gain(p,(c+d)/2),.5*(x['B']+gain(p,d))+1e-12)
                self.assertLessEqual(gain(p,np.c_[c[:,0],c[:,1:].sum(axis=1)]),x['B']+1e-12)
                self.assertLessEqual(x['G'],x['B']+1e-12)
                self.assertLessEqual(x['weak'],x['B']+1e-12)
                for t in [0.,.5,1.]:
                    refined=np.c_[c[:,:2],(1-t)*c[:,2],np.diag(t*c[:,2])]
                    self.assertAlmostEqual(gain(p,refined),x['B']+t*(x['refine_all_other']-x['B']))
                if n==2:
                    self.assertAlmostEqual(gain(np.array([.5,.5]),c),np.abs(c[0]-c[1]).sum()/4)

    def test_budget(self):
        g = [np.arange(3),np.arange(3,7)]
        np.testing.assert_allclose(allocation([0,1,0,3,3,3,3],g),[.25,1,.25,.5,.5,.5,.5])
        for rate in [0,.25,.5,.75,1]:
            np.testing.assert_allclose(allocation(np.ones(7),g,rate),rate)
        with self.assertRaises(ValueError):
            unit([.2,-.8])


if __name__=='__main__':
    unittest.main()
