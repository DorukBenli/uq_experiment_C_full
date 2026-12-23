import ast, copy, json, string
from pathlib import Path

def funcs(path,names):
    tree=ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    ns={'string':string}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),path,'exec'),ns)
    return ns
third=funcs('research/reply-value/gpu/third.py',{'redacted','history','post_prompt'})
lit=funcs('research/reply-value/gpu/literal3.py',{'facet'})
rows=[json.loads(x) for x in Path('../tmp/ask-again-clariq/records.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
rows=[r for r in rows if isinstance(r.get('q3'),str) and r['q3'].strip() and isinstance(r.get('a3'),str) and r['a3'].strip()]
for r in rows:
    m=copy.deepcopy(r); m['a3']='SENTINEL_ACTUAL_REPLY'; m['facet_id']='SENTINEL_GOLD'; m['id']='SENTINEL_RECORD_ID'
    for o in m['options']: o['id']='SENTINEL_OPTION_ID'
    for answer in ('Yes','No'):
        for reverse in (False,True):
            prompt,letters,ids=lit['facet'](r,answer,reverse)
            expected,expected_ids=third['post_prompt'](third['redacted'](r),answer,r['options'],reverse)
            assert prompt==expected and ids==expected_ids and letters==list(string.ascii_uppercase[:len(ids)])
            mutated,_,_=lit['facet'](m,answer,reverse)
            assert mutated==prompt
            assert all(s not in prompt for s in ('SENTINEL_ACTUAL_REPLY','SENTINEL_GOLD','SENTINEL_RECORD_ID','SENTINEL_OPTION_ID'))
print(f'PASS {len(rows)} eligible rows, {len(rows)*4} exact prompts and leakage checks')
