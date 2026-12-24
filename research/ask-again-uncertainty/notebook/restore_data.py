"""Extract embedded public input data without executing notebook source."""
import ast,base64,gzip,hashlib,json,lzma
from pathlib import Path

project=Path(__file__).resolve().parents[1]


def restore():
    cells=json.loads((project/'notebook/section.ipynb').read_text(encoding='utf8'))['cells']
    def large(i):
        tree=ast.parse(''.join(cells[i-37]['source']))
        return max((v.value for v in ast.walk(tree) if isinstance(v,ast.Constant) and isinstance(v.value,str)),key=len)
    data=project/'holdout/data'
    digests=json.loads((data/'manifest.json').read_text(encoding='utf8'))['dataset_sha256']
    def write(p,b,h):
        assert hashlib.sha256(b).hexdigest()==h,p
        if p.exists():
            if p.read_bytes()!=b: raise FileExistsError(p)
        else:
            with p.open('xb') as f:f.write(b)
        print('Verified',p.name,h)
    hold=json.loads(lzma.decompress(base64.b64decode(large(55))))
    for name in ('situated.json','situated_counterfactual.json'):
        write(data/name,hold[name].encode(),digests[name])
    transfer=project/'transfer'
    meta=json.loads((transfer/'build_metadata.json').read_text(encoding='utf8'))
    write(transfer/'multiwoz_transfer.json',gzip.decompress(base64.b64decode(large(47))),meta['output_sha256'])


if __name__=='__main__': restore()
