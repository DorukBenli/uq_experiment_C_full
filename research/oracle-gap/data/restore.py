"""Extract the public replay rows from this study's notebook without executing it."""
from pathlib import Path
import ast,gzip,base64,hashlib,json
here=Path(__file__).resolve().parent
book=json.loads((here.parent/'notebook/section.ipynb').read_text(encoding='utf8'))
cell=next(c for c in book['cells'] if c['id']=='lFcgjg7xfo7r')
payload,=[x.args[0].value for x in ast.walk(ast.parse(''.join(cell['source']))) if isinstance(x,ast.Call) and getattr(x.func,'id',None)=='og_records' and isinstance(x.args[0],ast.Constant)]
raw=gzip.decompress(base64.b64decode(payload,validate=True))
assert hashlib.sha256(raw).hexdigest()=='7f4b4e08b4d2014ccdc59aae84ecde2da66d9b96298c1660aaf63262eaae5788'
p=here/'records.jsonl'
if p.exists():
    assert p.read_bytes()==raw
else:
    with p.open('xb') as f:f.write(raw)
print('Verified',len(raw.splitlines()),'replay records')
