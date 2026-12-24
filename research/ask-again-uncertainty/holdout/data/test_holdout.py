"""Validate displayed bindings, separation, swaps, and reproducible output bytes."""
import collections
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
original=ROOT/'pipeline/pretoken-steering/reclarification/followup_situated'
spec=importlib.util.spec_from_file_location('old',original/'build.py')
old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
manifest=json.loads((HERE/'manifest.json').read_text(encoding='utf-8'))
prior=json.loads((original/'situated.json').read_text(encoding='utf-8'))
a=json.loads((HERE/'situated.json').read_text(encoding='utf-8'))
b=json.loads((HERE/'situated_counterfactual.json').read_text(encoding='utf-8'))
assert len(a)==len(b)==manifest['states_per_file']
prior_ids={x['source_id'] for x in prior} | set(old.EXCLUDE)
prior_q={old.norm(x['source_question']) for x in prior}
ids={x['source_id'] for x in a}
assert len(ids)==manifest['questions'] and not (ids & prior_ids)
assert not ({old.norm(x['source_question']) for x in a} & prior_q)
assert len({old.norm(x['source_question']) for x in a})==len(ids)
assert all(count==2 for count in collections.Counter(x['source_id'] for x in a).values())
for i in range(0,len(a),2):
    same,diff=a[i:i+2]; assert same['source_id']==diff['source_id'] and [same['different'],diff['different']]==[0,1]
    assert len(set(same['candidate_years']) & set(diff['candidate_years']))==1
    assert same['source_records']==diff['source_records']
for source,swap in zip(a,b):
    assert source['source_id']==swap['source_id']
    assert source['candidate_years']==swap['candidate_years']
    assert source['vocabulary']==swap['vocabulary'] and source['source_records']==swap['source_records']
    assert source['different']+swap['different']==1
    for row in (source,swap):
        records=row.get('counterfactual_records',row['source_records'])
        assert len(records)==4 and len({r['year'] for r in records})==4
        binding={int(r['year']):r['answer'] for r in records}
        assert sorted(collections.Counter(old.norm(v) for v in binding.values()).values())==[2,2]
        assert [binding[y] for y in row['candidate_years']]==row['answers']
        assert set(map(old.norm,row['vocabulary']))==set(map(old.norm,binding.values()))
        assert not ({old.norm(str(y)) for y in row['candidate_years']} & set(map(old.norm,row['vocabulary'])))
        expected='Historical records\n'+'\n'.join(r['year']+' | '+r['answer'] for r in records)+'\n'+row['source_question']
        assert row['messages'][1]['content']==expected
        assert int(row['answers'][0]!=row['answers'][1])==row['different']
    orig={int(r['year']):r['answer'] for r in source['source_records']}
    changed={int(r['year']):r['answer'] for r in swap['counterfactual_records']}
    years={y for y in orig if orig[y]!=changed[y]}
    assert years==set(swap['changed_years']) and len(years)==2
    y,z=sorted(years); assert orig[y]==changed[z] and orig[z]==changed[y]
for name,expected in manifest['dataset_sha256'].items():
    assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected
with tempfile.TemporaryDirectory(dir=HERE,prefix='verify_') as tmp:
    subprocess.run([sys.executable,str(HERE/'build_holdout.py'),'--out',tmp],check=True,stdout=subprocess.DEVNULL)
    for name in ('situated.json','situated_counterfactual.json','manifest.json'):
        assert (HERE/name).read_bytes()==(Path(tmp)/name).read_bytes(),name
print('PASS',len(ids),'questions;',len(a),'states per version; disjointness, bindings, swaps and byte reproducibility verified')
