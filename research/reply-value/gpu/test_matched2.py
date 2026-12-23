import ast,json,string
from pathlib import Path
old=ast.parse(Path('../research/ask-again-continuation/code/model_inference.py').read_text(encoding='utf-8'))
main=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='main')
ns={'string':string}; exec(compile(ast.Module(body=[n for n in main.body if isinstance(n,ast.FunctionDef) and n.name in ('history','facet')],type_ignores=[]),'old','exec'),ns)
new=ast.parse(Path('research/reply-value/gpu/matched2.py').read_text(encoding='utf-8'))
ns2={'string':string}; exec(compile(ast.Module(body=[n for n in new.body if isinstance(n,ast.FunctionDef) and n.name=='facet'],type_ignores=[]),'new','exec'),ns2)
rows=[json.loads(x) for x in Path('../tmp/ask-again-clariq/records.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
for r in rows:
 for answer in (r['a2'],'Yes','No'):
  for reverse in (False,True):
   assert ns['facet'](dict(r,a2=answer),'post',reverse)==ns2['facet'](r,answer,reverse)
print('PASS',len(rows)*6,'exact matched prompt comparisons')
