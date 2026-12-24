"""Freeze a conservative lexical-disjoint sensitivity subset and cluster map."""
import collections
import difflib
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ORIGINAL=HERE.parents[3]/'pipeline/pretoken-steering/reclarification/followup_situated'
spec=importlib.util.spec_from_file_location('old',ORIGINAL/'build.py')
old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
new=json.loads((HERE/'situated.json').read_text(encoding='utf-8'))[::2]
audit=json.loads((HERE/'near_duplicate_audit.json').read_text(encoding='utf-8'))
excluded={x['source_id'] for x in audit['flagged']}
retained={r['source_id']:old.norm(r['source_question']) for r in new if r['source_id'] not in excluded}
parent={qid:qid for qid in retained}
def find(x):
    while parent[x]!=x:
        parent[x]=parent[parent[x]]; x=parent[x]
    return x
def union(x,y):
    x,y=find(x),find(y)
    if x!=y: parent[max(x,y)]=min(x,y)
edges=[]
for (i,x),(j,y) in itertools.combinations(sorted(retained.items()),2):
    score=difflib.SequenceMatcher(None,x,y).ratio()
    if score>=.80:
        union(i,j); edges.append([i,j,score])
mapping={qid:find(qid) for qid in sorted(retained)}
groups=collections.Counter(mapping.values())
out={'protocol':'Exclude any source ID with a normalized casefolded SequenceMatcher character ratio >= 0.80 to any of the original 63 or any original EXCLUDE question. Among retained IDs, connect pairs at the same threshold; cluster ID is the lexicographically smallest ID in each connected component. Lexical similarity is a conservative heuristic, not semantic equivalence.',
     'threshold':0.8,'original_states_sha256':hashlib.sha256((HERE/'situated.json').read_bytes()).hexdigest(),
     'original_questions':len(new),'excluded_count':len(excluded),'excluded_ids':sorted(excluded),
     'retained_questions':len(retained),'retained_states_per_version':2*len(retained),
     'cluster_count':len(groups),'multi_question_clusters':sum(v>1 for v in groups.values()),
     'cluster_size_counts':dict(collections.Counter(str(v) for v in groups.values())),
     'edges':edges,'cluster_by_source_id':mapping}
path=HERE/'sensitivity_clusters.json'
with path.open('x',encoding='utf-8',newline='\n') as f:json.dump(out,f,ensure_ascii=False,indent=2); f.write('\n')
print(json.dumps({k:out[k] for k in ('original_questions','excluded_count','retained_questions','retained_states_per_version','cluster_count','multi_question_clusters','cluster_size_counts')},indent=2))
print('sha256',hashlib.sha256(path.read_bytes()).hexdigest())
