"""Compare reader prompts byte-for-byte with archived scorer's actual functions."""
import ast, json, string
from pathlib import Path
old=ast.parse(Path('../research/ask-again-continuation/code/model_inference.py').read_text(encoding='utf-8'))
main=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='main')
oldfuncs=[n for n in main.body if isinstance(n,ast.FunctionDef) and n.name in ('history','facet')]
ns={'string':string}; exec(compile(ast.Module(body=oldfuncs,type_ignores=[]),'<original>','exec'),ns)
new=ast.parse(Path('research/reply-value/gpu/reader.py').read_text(encoding='utf-8-sig'))
newfacet=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name=='facet')
ns2={'string':string}; exec(compile(ast.Module(body=[newfacet],type_ignores=[]),'<reader>','exec'),ns2)
rows=[json.loads(x) for x in Path('../tmp/ask-again-clariq/records.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
for row in rows:
 for answer in ('Yes','No'):
  r=dict(row,a2=answer)
  for reverse in (False,True):
   assert ns['facet'](r,'post',reverse)==ns2['facet'](r,answer,reverse)
print('PASS',len(rows)*4,'exact prompt, letters and option-order comparisons')
