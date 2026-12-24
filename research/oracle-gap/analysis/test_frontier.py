import copy
import unittest
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from core import SCALAR_SIGNALS
from frontier import frontier,evaluate


def lp(g1,g2,groups,exact=False):
    two=g2 is not None; actions=3 if two else 2
    n=len(g1);m=len(groups);objective=[];cost=[]
    for g in groups:
        mass=len(g);objective.extend([0,-mass*np.mean(g1[g])]+([-mass*np.mean(g2[g])] if two else []));cost.extend([0,mass]+([2*mass] if two else []))
    eq=np.zeros((m,m*actions))
    for i in range(m):eq[i,i*actions:(i+1)*actions]=1
    aeq=eq;beq=np.ones(m);aub=np.array([cost]);bub=[n*.5]
    if exact:aeq=np.vstack([eq,cost]);beq=np.r_[beq,n*.5];aub=None;bub=None
    opt=linprog(objective,A_ub=aub,b_ub=bub,A_eq=aeq,b_eq=beq,bounds=(0,1),method='highs')
    if not opt.success:raise RuntimeError(opt.message)
    return -opt.fun

class Tests(unittest.TestCase):
    def test_ties_and_nonpositive(self):
        p=frontier([1,1]);np.testing.assert_allclose(p[:,1],[.5,.5])
        p=frontier([-1,0],[-.5,0]);np.testing.assert_allclose(p[:,0],[1,1])
        p=frontier([-1,-1],exact=True);np.testing.assert_allclose(p[:,1],[.5,.5])
        p=frontier([0,0],[1,1]);np.testing.assert_allclose(p[:,2],[.25,.25])
        self.assertAlmostEqual((p[:,1]+2*p[:,2]).sum(),1)
    def test_equal_history_ties(self):
        p=frontier([1,0,-1],[1,2,2],groups=[np.array([0,1]),np.array([2])])
        np.testing.assert_allclose(p[0],p[1]);self.assertLessEqual(sum(p[:,1]+2*p[:,2]),1.5)
    def test_against_scipy_lp(self):
        rng=np.random.default_rng(912)
        for n in range(2,13):
            for _ in range(12):
                g1=rng.normal(size=n);g2=rng.normal(size=n)
                # A multi-member visible-history group plus singleton groups.
                groups=[np.array([0,1])]+[np.array([i]) for i in range(2,n)]
                for two in (False,True):
                    p=frontier(g1,g2 if two else None,groups=groups)
                    gain=p[:,1]@g1+(p[:,2]@g2 if two else 0)
                    self.assertAlmostEqual(gain,lp(g1,g2 if two else None,groups),places=8)
                p=frontier(g1,groups=groups,exact=True)
                self.assertAlmostEqual(p[:,1]@g1,lp(g1,None,groups,True),places=8)
    def test_full_api_and_no_future_features(self):
        rows=[];data=[];third=[]
        for i in range(9):
            topic='a' if i<4 else 'b' if i<8 else 'c'
            # Two visibly identical histories have different future transcripts/outcomes.
            key=0 if i in (0,1) else i
            rows.append({'id':str(i),'topic_id':topic,'request':'r'+str(key),'q1':'q1','a1':'first','q2':'q2',
                         'q3':'future' if i<8 else '', 'a2':'reply'+str(i),'a3':'third' if i<8 else '',
                         'options':[{'id':'a','text':'A'},{'id':'b','text':'B'}]})
            x={'id':str(i),'topic_id':topic,'D_U':int(i%2==0),'T_U':int(i%3==0)}
            x.update({k:(i%4)*.1 for k in SCALAR_SIGNALS});data.append(x)
            third.append(float(i%3!=0) if i<8 else np.nan)
        df=pd.DataFrame(data);h=np.arange(36,dtype=float).reshape(9,4)
        summary,fr=evaluate(rows,df,h,np.array(third),draws=100,seed=8)
        self.assertEqual(summary['n_complete'],8);self.assertEqual(summary['n_missing'],1)
        for name in ('forecast_one','forecast_two','oracle_history_one','oracle_history_two'):
            np.testing.assert_allclose(fr.loc[0,[name+'_p0',name+'_p1',name+'_p2']].to_numpy(float),fr.loc[1,[name+'_p0',name+'_p1',name+'_p2']].to_numpy(float))
        changed=copy.deepcopy(rows)
        for r in changed:r['a2']='changed actual reply';r['q3']='new future question' if r['q3'] else '';r['a3']='new future reply' if r['a3'] else ''
        summary2,fr2=evaluate(changed,df,h,np.array(third),draws=100,seed=8)
        np.testing.assert_allclose(fr[['forecast_gain1','forecast_gain2']],fr2[['forecast_gain1','forecast_gain2']])
        self.assertEqual(summary,summary2)
    def test_bad_complete_history(self):
        with self.assertRaises(ValueError):frontier([.2,np.nan])
        with self.assertRaises(ValueError):frontier([.2,.3],groups=[[0],[0]])

if __name__=='__main__':unittest.main()
