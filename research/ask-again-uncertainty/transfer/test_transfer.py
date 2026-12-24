import collections
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2]
source = root/'pipeline/pretoken-steering/reclarification/followup_audit'
src = {}
for f in ('hybrid-balanced-cases.json', 'supplement-hybrid.json'):
    src.update({r['id']: r for r in json.loads((source/f).read_text(encoding='utf-8'))})
rows = json.loads((here/'multiwoz_transfer.json').read_text(encoding='utf-8'))
for r in rows:
    original = src[r['source_id']]
    assert r['dialogue_id'] == original['dialogue_id']
    assert r['domain'] == original['domain'] and r['target'] == original['target']
    for turn, msg in zip(original['raw_turns'], r['messages'][1:]): assert turn in msg['content']
    records = dict(line.split(' | ',1) for line in r['messages'][0]['content'].splitlines()[1:])
    assert len(records) == 4 and sorted(collections.Counter(records.values()).values()) == [2,2]
    assert len(set(r['candidate_names'])) == 2
    assert [records[n] for n in r['candidate_names']] == r['answers']
    assert set(records.values()) == set(r['vocabulary'])
    assert int(r['answers'][0] != r['answers'][1]) == r['different'] == original['label']
    lines = original['messages'][0]['content'].splitlines()
    i = next(i for i,l in enumerate(lines) if l.startswith('name | '))
    names = [l.split(' | ')[0] for l in lines[i+1:] if ' | ' in l]
    eligible = {names[original['shown_ids'].index(x)] for x in original['eligible_ids']}
    assert set(r['candidate_names']) <= eligible
assert len(rows) + 14 == 156
print('PASS:', len(rows), 'rows; raw dialogue, eligible names, labels, balanced catalogue and answers verified')
