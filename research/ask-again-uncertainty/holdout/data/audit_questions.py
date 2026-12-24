"""Lexical candidate audit only: high similarity requires human judgment."""
import difflib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ORIGINAL=HERE.parents[3]/'pipeline/pretoken-steering/reclarification/followup_situated'
spec=importlib.util.spec_from_file_location('old',ORIGINAL/'build.py')
old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
prior={r['source_id']:r['source_question'] for r in json.loads((ORIGINAL/'situated.json').read_text(encoding='utf-8'))}
for split in ('test','dev','train'):
    for row in old.load(HERE/'source',split):
        if str(row['id']) in old.EXCLUDE: prior[str(row['id'])]=row['question']
new=json.loads((HERE/'situated.json').read_text(encoding='utf-8'))[::2]
flagged=[]
for row in new:
    q=old.norm(row['source_question'])
    sim,qid,question=max((difflib.SequenceMatcher(None,q,old.norm(text)).ratio(),qid,text) for qid,text in prior.items())
    if sim>=.80:
        flagged.append(dict(source_id=row['source_id'],question=row['source_question'],
                            matched_id=qid,matched_question=question,similarity=sim,
                            matched_kind='excluded_id' if qid in old.EXCLUDE else 'original_63'))
result={'method':'For each new source question, closest prior/excluded question by character SequenceMatcher on NFKC/casefold/whitespace normalized text; report similarity >= 0.80; false positives and false negatives expected.',
        'threshold':.8,'flagged':sorted(flagged,key=lambda x:(-x['similarity'],x['source_id'])),
        'note':'This heuristic does not itself exclude or assess semantic equivalence. Dataset remains exact-normalization-disjoint only.'}
path=HERE/'near_duplicate_audit.json'
with path.open('x',encoding='utf-8',newline='\n') as f: json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
print('lexical review candidates',len(flagged))
