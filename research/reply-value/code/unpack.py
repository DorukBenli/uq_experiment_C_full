"""Verify manifest and import only the named numeric records and logs."""
import hashlib
from pathlib import Path
import sys
import zipfile

here = Path(__file__).resolve().parents[1]
third = '--third' in sys.argv
rev = '--revision' in sys.argv
tag = 'third' if third else 'forecasts'
manifest = (here/'experiments/logs'/('revision-manifest.txt' if rev else 'third-manifest.txt' if third else 'download-manifest.txt')).read_text().strip().splitlines()
names = {line.split()[0]:line.split()[2] for line in manifest[:-1]}
target = here/'experiments'/('paired_r2.zip' if rev else f'reply_{tag}.zip')
digest = lambda data:hashlib.sha256(data).hexdigest()
assert digest(target.read_bytes())==manifest[-1].split()[1]
with zipfile.ZipFile(target) as f:
    assert len(names)==len(f.namelist())==(16 if rev else 8 if third else 18) and set(names)==set(f.namelist())
    for name,sha in names.items():
        assert Path(name).name==name and name.endswith(('.log','.jsonl'))
        b = f.read(name)
        assert digest(b)==sha
        p = here/'gpu'/name
        if p.exists():
            assert p.read_bytes()==b
        else:
            p.write_bytes(b)
print("Verified all",len(names),"files.")
