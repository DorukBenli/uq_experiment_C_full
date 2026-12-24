import ast
import copy
import importlib.util
import string
import unittest
from pathlib import Path

P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('runner',P/'runner.py'); r=importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
ROOT=P.parents[2]
def legacy(path,name):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CATEGORIES' for t in n.targets)]
    env={'string':string};exec(compile(tree,str(path),'exec'),env);return env[name]

class Tests(unittest.TestCase):
    def setUp(self):
        self.row=dict(id='x',request='Need one',q1='First?',a1='Yes',q2='Second?',a2='No, blue',options=[dict(id='1',text='red'),dict(id='2',text='blue'),dict(id='3',text='green')])
    def test_legacy(self):
        facet=legacy(ROOT/'research/reply-value/gpu/matched2.py','facet'); channel=legacy(ROOT/'research/reply-value/gpu/channel_v2.py','prompt')
        for rev in (False,True):
            for arm,answer in [('T_U',self.row['a2']),('Y','Yes'),('N','No')]: self.assertEqual(r.facet(self.row,arm,rev),facet(self.row,answer,rev)[0])
            for o in self.row['options']: self.assertEqual(r.channel(self.row,o,rev),channel(self.row,o,rev)[0])
    def test_cues_and_no_leak(self):
        d=r.facet(self.row,'D_U'); q=r.facet(self.row,'Q'); t=r.facet(self.row,'T_U')
        self.assertNotIn(self.row['q2'],d); self.assertNotIn(self.row['a2'],q); self.assertIn(self.row['q2'],q); self.assertIn(self.row['a2'],t)
        self.assertEqual(r.facet(self.row,'D_R'),d.replace('\n\nAnswer:','\nOriginal request: '+self.row['request']+'\n\nAnswer:'))
        self.assertEqual(r.facet(self.row,'T_C'),t.replace('\n\nAnswer:','\nOriginal request: Please use the information in this conversation.\n\nAnswer:'))
    def test_validate(self):
        r.validate([self.row]); bad=copy.deepcopy(self.row);bad['target']='1'
        with self.assertRaises(ValueError):r.validate([bad])
        with self.assertRaises(ValueError):r.validate([self.row,self.row])
        bad=copy.deepcopy(self.row);bad['options'][1]['id']='1'
        with self.assertRaises(ValueError):r.validate([bad])

if __name__=='__main__': unittest.main()
