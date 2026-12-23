"""Package the executable replay, reports and numeric evidence only."""
from pathlib import Path
import zipfile
import hashlib

root=Path(__file__).resolve().parents[1]
paths=['*.md','*.html','*.yaml','*.py','code/*.py','gpu/*.py','gpu/*-validation.json','gpu/*.md',
       'audit/*.py','audit/*.md','audit/*results.json','audit/review-sample.json','audit/role-codes.json',
       'experiments/*.zip','experiments/registry.jsonl','experiments/logs/*.txt','experiments/results/*.json',
       'experiments/results/*.csv','experiments/results/*.png','reviews/*.md','workers/*/*.md']
files=sorted({p for pattern in paths for p in root.glob(pattern) if p.is_file()})
assert len(list((root/'experiments').glob('*.zip')))==4
dst=root/'replay-bundle.zip'
with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files:
        assert 'local-data' not in p.parts and p.name not in ('inputs.jsonl','records.jsonl','blind.jsonl')
        z.write(p,'reply-value/'+p.relative_to(root).as_posix())
with zipfile.ZipFile(dst) as z:
    assert z.testzip() is None
print(len(files),'files',dst.stat().st_size,'bytes',hashlib.sha256(dst.read_bytes()).hexdigest())
