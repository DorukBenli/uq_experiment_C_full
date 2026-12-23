import ast,json,copy,string
from pathlib import Path
p=Path('research/reply-value/gpu/third.py'); tree=ast.parse(p.read_text(encoding='utf-8-sig'))
body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('redacted','history','channel_prompt','post_prompt')]
ns={'string':string,'CATEGORIES':{'yes':'Yes or an affirmative reply','no':'No or a negative reply','other':'Another contentful, nonbinary reply'}}
exec(compile(ast.Module(body=body,type_ignores=[]),str(p),'exec'),ns)
rows=[json.loads(x) for x in Path('../tmp/ask-again-clariq/records.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
eligible=[r for r in rows if isinstance(r.get('q3'),str) and r['q3'].strip() and isinstance(r.get('a3'),str) and r['a3'].strip()]
for r in eligible:
 changed=copy.deepcopy(r); changed['a3']='UNIQUE_HIDDEN_A3'; changed['facet_id']='UNIQUE_HIDDEN_GOLD'; changed['id']='UNIQUE_HIDDEN_ID'
 for o in changed['options']: o['id']='UNIQUE_HIDDEN_OPTION_ID'
 for a,b in zip(r['options'],changed['options']):
  for rev in (False,True):
   prompt,order=ns['channel_prompt'](ns['redacted'](r),a['text'],rev)
   assert (prompt,order)==ns['channel_prompt'](ns['redacted'](changed),b['text'],rev)
   assert all(x not in prompt for x in ('UNIQUE_HIDDEN_A3','UNIQUE_HIDDEN_GOLD','UNIQUE_HIDDEN_ID','UNIQUE_HIDDEN_OPTION_ID'))
 for rev in (False,True):
  post,_=ns['post_prompt'](ns['redacted'](changed),changed['a3'],changed['options'],rev)
  assert 'UNIQUE_HIDDEN_A3' in post and 'UNIQUE_HIDDEN_GOLD' not in post and 'UNIQUE_HIDDEN_OPTION_ID' not in post
print('eligible',len(eligible),'channel leakage and observed endpoint checks passed')
