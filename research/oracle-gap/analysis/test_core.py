import copy
import math
import unittest
import numpy as np
import pandas as pd
from core import build, SIGNALS, SCALAR_SIGNALS, score_pre, action


def arm(f,r=None,mass=0.9):
    return {'f':list(f),'r':list(f if r is None else r),'mass_f':mass,'mass_r':mass}

def fixture(i='x', ids=('a','b'), gold='a'):
    row={'id':i,'topic_id':'t','facet_id':gold,'options':[{'id':z,'text':z} for z in ids]}
    result={'id':i,'option_ids':list(ids),'arms':{},'channel':[arm([1,0,0]),arm([0,1,0])]}
    for k in ('D_U','D_R','D_C','Q','T_U','T_R','T_C'):result['arms'][k]=arm([.8,.2])
    result['arms']['Y']=arm([1,0]);result['arms']['N']=arm([0,1])
    return row,result

class Tests(unittest.TestCase):
    def test_analytic_identity_and_reader_gain(self):
        r,x=fixture();z=build([r],[x]).iloc[0]
        self.assertAlmostEqual(z.B,.2);self.assertAlmostEqual(z.G,.2)
        self.assertAlmostEqual(z.MI,-.8*math.log(.8)-.2*math.log(.2))
        self.assertAlmostEqual(z.H,z.MI);self.assertAlmostEqual(z.channel_H,z.MI)
        self.assertAlmostEqual(z.spherical,1-math.sqrt(.68))
        self.assertAlmostEqual(z.gini,.32);self.assertAlmostEqual(z.margin,-.6)
        self.assertAlmostEqual(z.ask_confidence_U,.2)
        self.assertEqual(z.D_U,1);self.assertEqual(z.D_E,1)
    def test_independence_of_gold_and_actual_reply_arms(self):
        r,x=fixture(); a=build([r],[x]);r2=copy.deepcopy(r);x2=copy.deepcopy(x)
        r2['facet_id']='b'
        for k in ('T_U','T_R','T_C'):x2['arms'][k]=arm([.01,.99])
        b=build([r2],[x2]);pd.testing.assert_frame_equal(a[list(SIGNALS)],b[list(SIGNALS)])
        self.assertEqual(a.iloc[0].T_U,1);self.assertEqual(b.iloc[0].T_U,1)
        self.assertNotEqual(a.iloc[0].D_U,b.iloc[0].D_U)
    def test_canonical_order_and_exact_ties(self):
        r,x=fixture(ids=('z','a'),gold='a')
        for k in ('D_U','D_R','D_C'):x['arms'][k]=arm([.5,.5])
        z=build([r],[x]).iloc[0];self.assertEqual(z.D_U,1);self.assertEqual(z.D_E,1)
        self.assertEqual(action(np.array([.5,.5]),['z','a']),1)
        x['arms']['D_U']=arm([.9,.1],[.1,.9]);z=build([r],[x]).iloc[0]
        self.assertEqual(z.D_U,1);self.assertGreater(z.order_JS,0);self.assertEqual(z.changed_order_actions,1)
    def test_lexicographic_B_H(self):
        r1,x1=fixture('1');r2,x2=fixture('2');r3,x3=fixture('3')
        for k in ('D_U','D_R','D_C'):x2['arms'][k]=arm([.6,.4]);x3['arms'][k]=arm([.8,.2])
        for x in (x1,x2,x3):x['channel']=[arm([.2,.3,.5]),arm([.2,.3,.5])]
        z=build([r1,r2,r3],[x1,x2,x3])
        self.assertTrue((z.B==0).all());self.assertEqual(z.B_H.tolist(),[0,1,0]);self.assertNotIn('B_H',SCALAR_SIGNALS)
    def test_validation(self):
        r,x=fixture(); cases=[]
        a=copy.deepcopy(x);a['id']='wrong';cases.append(a)
        a=copy.deepcopy(x);a['option_ids'].reverse();cases.append(a)
        a=copy.deepcopy(x);a['arms']['D_U']['f']=[.5,.6];cases.append(a)
        a=copy.deepcopy(x);a['channel'][0]['f']=[float('nan'),0,1];cases.append(a)
        a=copy.deepcopy(x);a['arms']['T_U']['mass_f']=0;cases.append(a)
        a=copy.deepcopy(x);del a['arms']['Q'];cases.append(a)
        for item in cases:
            with self.assertRaises(ValueError):build([r],[item])
        with self.assertRaises(ValueError):build([r,r],[x,x])
        with self.assertRaises(ValueError):build([],[])
    def test_signed_reader_gain(self):
        r,x=fixture();x['arms']['Y']=arm([0,1]);x['arms']['N']=arm([1,0]);z=build([r],[x]).iloc[0]
        self.assertAlmostEqual(z.G,-.8);self.assertGreater(z.B,z.G)
    def test_question_and_cue_features(self):
        r,x=fixture();x['arms']['Q']=arm([.5,.5]);x['arms']['D_R']=arm([.2,.8]);z=build([r],[x]).iloc[0]
        self.assertAlmostEqual(z.Q_H,math.log(2));self.assertAlmostEqual(z.Q_shift,.3)
        self.assertGreater(z.cue_JS_R,0);self.assertEqual(z.changed_cue_actions,1)

if __name__=='__main__':unittest.main()
