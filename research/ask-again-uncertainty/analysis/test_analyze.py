import unittest
from analyze import metrics, normalize, correct, weights, auc, analyze, check_data
from pathlib import Path


def row(i=1):
    return dict(source_id=str(i),dataset='situated',candidate_years=[2000,2001],vocabulary=['A','B'],answers=['A','B'],different=1,model='test',evidence='full',p0=.8,p1=.1,p2=.9,ask=.4,direct='A',placebo='A',reply1='A',reply2='B')

class AnalysisTest(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(normalize('  Ａ  B\n'), 'a b')
        self.assertTrue(correct('Ａ  B','a b'))
        self.assertFalse(correct('answer: A','A'))
        self.assertFalse(correct('A?','A?'))
        self.assertTrue(correct(' A. ','A',True))
        self.assertFalse(correct('', ''))
    def test_score_and_gain(self):
        m=metrics(row())
        self.assertAlmostEqual(m['V'],.4)
        self.assertAlmostEqual(m['R'],0)
        self.assertAlmostEqual(m['S'],.4)
        self.assertAlmostEqual(m['G'],.5)
        self.assertAlmostEqual(m['G_align'],.5)
        self.assertEqual(m['wrong_to_correct'],.5)
        self.assertEqual(m['correct_to_wrong'],0)
        self.assertAlmostEqual(m['G_direct'],m['G']+m['G_turn'])
    def test_inconsistency_and_tie(self):
        r=row(); r.update(p0=.9,p1=.2,p2=.2)
        m=metrics(r); self.assertAlmostEqual(m['V'],0); self.assertAlmostEqual(m['R'],.6)
        r['p0']=.5; self.assertAlmostEqual(metrics(r)['R'],.3)
    def test_algebraic_zero_ties(self):
        r=row(); r.update(p0=.9,p1=.517,p2=.627)
        m=metrics(r); self.assertEqual(m['V'],0); self.assertEqual(m['R'],0); self.assertEqual(m['S'],0)
        r.update(p0=.1,p1=.5,p2=.4)
        m=metrics(r); self.assertEqual(m['V'],0); self.assertEqual(m['R'],0); self.assertEqual(m['S'],0)
        r.update(p0=.9,p1=.1,p2=.3)
        m=metrics(r); self.assertEqual(m['V'],0); self.assertAlmostEqual(m['R'],.6)
    def test_same_and_negative(self):
        r=row(); r.update(answers=['A','A'],different=0,placebo='A',reply1='B',reply2='A')
        m=metrics(r); self.assertEqual(m['G'],-.5); self.assertEqual(m['G_align'],0); self.assertEqual(m['correct_to_wrong'],.5)
    def test_ties_auc(self):
        self.assertEqual(weights([3,2,2,1],.5),[1,.5,.5,0])
        self.assertEqual(auc([1,1,0],[True,False,False]),.75)
        self.assertIsNone(auc([1],[True]))
    def test_bootstrap_and_duplicates(self):
        rs=[row(i) for i in range(4)]
        a=analyze(rs,50,4); self.assertEqual(a,analyze(rs,50,4))
        self.assertEqual(a['summary']['primary_interval'],[0,0])
        with self.assertRaises(ValueError): analyze(rs+[rs[0]],0)
    def test_archive(self):
        p=Path(__file__).resolve().parents[3]/'pipeline/pretoken-steering/reclarification/followup_situated'
        result=check_data(p); self.assertEqual(result['source_count'],63); self.assertEqual(result['states_per_version'],126)

if __name__=='__main__': unittest.main()
