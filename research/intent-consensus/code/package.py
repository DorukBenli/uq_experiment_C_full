"""Build one archive, with the prior numeric replay as a sibling, excluding the upstream texts."""
from pathlib import Path
import hashlib, zipfile
p=Path(__file__).resolve().parents[1]
original=p.parent/'reply-value/replay-bundle.zip'
target=p/'intent-consensus.zip'
patterns=['*.md','*.py','*.yaml','*.html','gpu/*.py','gpu/*.md','gpu/choices.json','code/*.py',
          'audit/*.py','audit/*.json','audit/*.md','workers/*.md','reviews/*.md','experiments/registry.jsonl',
          'experiments/evidence.zip','experiments/logs/*.txt','experiments/results/*.csv',
          'experiments/results/*.json','experiments/results/*.log','experiments/results/*.png']
files=sorted({f for pattern in patterns for f in p.glob(pattern) if f.is_file()})
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f,'intent-consensus/'+f.relative_to(p).as_posix())
    with zipfile.ZipFile(original) as source:
        assert source.testzip() is None
        for name in source.namelist():
            assert name.startswith('reply-value/') and not name.startswith('reply-value/local-data/')
            z.writestr(name,source.read(name))
with zipfile.ZipFile(target) as z:
    assert not any(name.endswith(('.tsv','records.jsonl','blind.jsonl','inputs.jsonl')) for name in z.namelist())
    assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
    print(len(z.namelist()),'members')
print(target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest())
