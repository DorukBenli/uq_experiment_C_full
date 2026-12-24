import copy
import unittest
from restatement import analyze_pairs, transcript_clusters


def row(i, dataset='situated'):
    return dict(source_id=str(i),dataset=dataset,candidate_years=[2000,2001],vocabulary=['X','Y'],answers=['X','X'],different=0,model='test',evidence='full',p0=.7,p1=.8,p2=.7,ask=.2,direct='2000',placebo='2001',reply1='X',reply2='X')

class Tests(unittest.TestCase):
    def test_pairs_and_coalitions(self):
        a=[row(1),row(2)]; b=copy.deepcopy(a)
        for r in b: r.update(direct='X',placebo='X',reply1='X',reply2='Y',neutral_named='2001')
        s=analyze_pairs(a,b,draws=20,seed=7)
        m=s['subgroups']['same_natural']['metrics']
        self.assertEqual(m['G']['original'],1);self.assertEqual(m['G']['revised'],-.5)
        self.assertEqual(m['AT']['change'],-.5);self.assertTrue(s['subgroups']['same_natural']['AT_fell'])
        self.assertEqual(m['G_named']['revised'],.5)
        self.assertEqual(s['echo_outside_menu']['candidate_menu_overlap_states'],0)
        self.assertEqual(s['echo_coalitions']['placebo']['old_echo__new_no_echo'],2)
        self.assertEqual(s,analyze_pairs(a,b,draws=20,seed=7))
    def test_integrity(self):
        a=[row(1)];b=copy.deepcopy(a); b[0]['answers']=['Y','Y']
        with self.assertRaises(ValueError): analyze_pairs(a,b,draws=0)
        with self.assertRaises(ValueError): analyze_pairs(a+a,a+a,draws=0)
        with self.assertRaises(ValueError): analyze_pairs(a,[],draws=0)
    def test_transcript_cluster(self):
        refs=[dict(dialogue_id='a',source_id='a/1'),dict(dialogue_id='b',source_id='b/1')]
        cases=[dict(id='a/1',raw_turns=['  Hi ']),dict(id='b/1',raw_turns=['hi'])]
        self.assertEqual(transcript_clusters(refs,cases),{'a':'a','b':'a'})
    def test_absent_catalogue_map(self):
        a=[row(1)];a[0]['dialogue_id']='d'
        with self.assertRaises(ValueError): analyze_pairs(a,a,draws=0)

if __name__=='__main__':unittest.main()
