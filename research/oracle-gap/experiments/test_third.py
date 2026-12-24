import ast, copy, importlib.util, string, unittest
from pathlib import Path
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('third',P/'third.py'); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
old=P.parents[2]/'research/reply-value/gpu/third.py'
tree=ast.parse(old.read_text(encoding='utf-8'))
tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('history','post_prompt')]
env={'string':string};exec(compile(tree,str(old),'exec'),env)

class Tests(unittest.TestCase):
    def setUp(self):
        self.row=dict(id='x',request='Need one',q1='First?',a1='Yes',q2='Second?',a2='No',q3='Third?',a3='Blue',options=[dict(id='1',text='red'),dict(id='2',text='blue'),dict(id='3',text='green')])
    def test_archived_template(self):
        for rev in (False,True):
            self.assertEqual(mod.prompt(self.row,rev),env['post_prompt'](self.row,self.row['a3'],self.row['options'],rev)[0])
    def test_validation(self):
        mod.validate([self.row])
        for key in ('target','facet_id'):
            x=copy.deepcopy(self.row);x[key]='1'
            with self.assertRaises(ValueError):mod.validate([x])
        x=copy.deepcopy(self.row);x['q3']=''
        with self.assertRaises(ValueError):mod.validate([x])
        x=copy.deepcopy(self.row);x['options'][1]['id']='1'
        with self.assertRaises(ValueError):mod.validate([x])
        with self.assertRaises(ValueError):mod.validate([self.row,self.row])

if __name__=='__main__': unittest.main()
