import copy
import unittest
from measure import measure


def row(i, placebo, dataset='situated'):
    return dict(source_id=str(i),dataset=dataset,candidate_years=[2000,2001],vocabulary=['A','B'],answers=['A','A'],different=0,model='t',evidence='full',p0=.6,p1=.8,p2=.9,ask=.2,direct='2000',placebo=placebo,reply1='A',reply2='A',generic_reminder='A',neutral_named='2000',placebo_prompt_tokens=10,generic_reminder_prompt_tokens=12, **{k+'_raw_ab':[[.5,.5],[.5,.5]] for k in ('p0','p1','p2','ask')})

class TestMeasure(unittest.TestCase):
    def test_echo_decomposition_and_ci(self):
        u=[row(1,'2000'),row(2,'B'),row(3,'A'),row(4,'A')];r=copy.deepcopy(u)
        for x,answer in zip(r,['A','A','2000','B']):x['placebo']=answer
        out=measure(u,r,draws=30,seed=12)
        s=out['subgroups']['primary_same_natural']; a=s['estimates']
        self.assertEqual(a['echo_eligible_count'],4)
        self.assertEqual(a['transition_counts'],{'echo_to_correct':1,'correct_to_echo':1,'other_to_correct':1,'correct_to_other':1})
        self.assertEqual(a['AP_change'],0);self.assertEqual(a['B'],0);self.assertEqual(a['echo_component']+a['other_component'],0)
        self.assertEqual(s['ci95']['B'],measure(u,r,draws=30,seed=12)['subgroups']['primary_same_natural']['ci95']['B'])
    def test_echo_exclusion_and_generic(self):
        u=[row(1,'2000')];u[0]['vocabulary']=['A','2000'];r=copy.deepcopy(u);r[0]['placebo']='A'
        x=measure(u,r,draws=2)['subgroups']['primary_same_natural']['estimates']
        self.assertEqual(x['echo_excluded_count'],1);self.assertNotIn('echo_component',x)
        self.assertEqual(x['R_minus_C_AP'],0)
    def test_sensitivity_and_forecast_validation(self):
        u=[row(1,'A'),row(2,'A')];r=copy.deepcopy(u)
        sens={'excluded_ids':['1'],'cluster_by_source_id':{'2':'z'}}
        x=measure(u,r,sensitivity=sens,draws=2);self.assertEqual(x['n_states'],1);self.assertEqual(x['n_clusters'],1)
        r[1]['p0']=.2
        with self.assertRaises(ValueError):measure(u,r,draws=2)
    def test_incomplete_named(self):
        u=[row(1,'A')];r=copy.deepcopy(u);r[0].pop('neutral_named')
        with self.assertRaises(ValueError):measure(u,r,draws=2)

if __name__=='__main__':unittest.main()
