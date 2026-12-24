import copy
import unittest
import numpy as np
from consensus import scores,PEER_SIGNALS,HELPER_SIGNALS


def arm(v,r=None):return {'f':list(v),'r':list(v if r is None else r),'mass_f':.9,'mass_r':.9}
def record(i='x'):
    return {'id':i,'facet_id':'a','a2':'observed yes','options':[{'id':'a'},{'id':'b'}]}
def result(p,i='x'):
    return {'id':i,'option_ids':['a','b'],'arms':{'D_U':arm(p),'D_R':arm([.1,.9]),'D_C':arm([.8,.2]),'Y':arm([1,0]),'N':arm([0,1]),'T_U':arm([1,0])},'channel':[arm([1,0,0]),arm([0,1,0])]}

class Tests(unittest.TestCase):
    def test_analytic_peer_and_helper(self):
        r=record();a=result([.9,.1]);b=result([.4,.6]);z=scores([r],{'q3_4':[a],'q3_06':[b]},'q3_4')
        self.assertAlmostEqual(z['peer_error'][0],.6);self.assertAlmostEqual(z['peer_B'][0],.4)
        self.assertAlmostEqual(z['peer_G'][0],.6) # evaluates target, not peer-optimal baseline
        self.assertAlmostEqual(z['peer_worst_cue_error'][0],.6)
        self.assertAlmostEqual(z['peer_mean_cue_error'][0],(.6+.4+.6)/3)
        self.assertEqual(z['peer_action_disagreement'][0],1)
        for name in ('error','entropy','B','G','worst_cue_error','mean_cue_error'):
            np.testing.assert_allclose(z['peer_'+name],z['helper_'+name])
        self.assertGreater(z['cross_JS'][0],0);self.assertGreater(z['pooled_entropy'][0],0)
    def test_independence_actual_outcomes(self):
        r=record();a=result([.9,.1]);b=result([.4,.6]);c=copy.deepcopy(a);d=copy.deepcopy(b); rr=copy.deepcopy(r)
        rr['facet_id']='b';rr['a2']='unrelated';c['arms']['T_U']={'invalid':'poison'};d['arms']['T_U']=None
        x=scores([r],{'q3_4':[a],'q3_06':[b]},'q3_4');y=scores([rr],{'q3_4':[c],'q3_06':[d]},'q3_4')
        for k in x:np.testing.assert_array_equal(x[k],y[k])
    def test_leave_target_out_and_small_model_helper(self):
        r=record();d={'q3_06':[result([.9,.1])],'q3_17':[result([.3,.7])],'q3_4':[result([.7,.3])]}
        x=scores([r],d,'q3_06');self.assertAlmostEqual(x['peer_error'][0],.5);self.assertAlmostEqual(x['helper_error'][0],.7)
        d['q3_06'][0]['arms']['D_U']=arm([.8,.2]);y=scores([r],d,'q3_06')
        self.assertAlmostEqual(x['peer_entropy'][0],y['peer_entropy'][0]);self.assertAlmostEqual(x['peer_B'][0],y['peer_B'][0])
    def test_missing_helper_and_alias_validation(self):
        r=record();a=result([.9,.1]);b=result([.4,.6]);x=scores([r],{'primary':[a],'peer':[b]},'primary')
        self.assertEqual(set(x),set(PEER_SIGNALS));self.assertFalse(set(HELPER_SIGNALS)&set(x))
        with self.assertRaises(ValueError):scores([r],{'q3_4':[a],'q3_06':[b],'Qwen/Qwen3-0.6B':[b]},'q3_4')
        with self.assertRaises(ValueError):scores([r],{'q3_4':[a],'Qwen/Qwen3-4B':[a],'q3_06':[b]},'q3_4')
    def test_validation(self):
        r=record();a=result([.9,.1]);b=result([.4,.6]);bad=copy.deepcopy(b);bad['option_ids'].reverse()
        with self.assertRaises(ValueError):scores([r],{'q3_4':[a],'q3_06':[bad]},'q3_4')
        bad=copy.deepcopy(b);bad['arms']['D_U']['f']=[.5,.7]
        with self.assertRaises(ValueError):scores([r],{'q3_4':[a],'q3_06':[bad]},'q3_4')
        with self.assertRaises(ValueError):scores([r],{'q3_4':[a]},'q3_4')
        with self.assertRaises(ValueError):scores([r,r],{'q3_4':[a,a],'q3_06':[b,b]},'q3_4')
    def test_canonical_probabilities_and_order_invariance(self):
        r=record();a=result([.9,.1]);b=result([.4,.6]);a['arms']['D_U']=arm([.8,.2],[1,0]);
        z=scores([r],{'q3_4':[a],'q3_06':[b]},'q3_4');zz=scores([r],{'q3_06':[b],'q3_4':[a]},'q3_4')
        for k in z:np.testing.assert_array_equal(z[k],zz[k])
        self.assertAlmostEqual(z['peer_error'][0],.6)

if __name__=='__main__':unittest.main()
