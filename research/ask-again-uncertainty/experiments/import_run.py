"""Safely ingest the bounded Colab study export, verifying every file before writing."""
import argparse, hashlib, json, zipfile
from pathlib import Path


def ingest(archive,expected,destination):
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=expected:
        raise ValueError('Wrong or incomplete study archive')
    destination=destination.resolve()
    with zipfile.ZipFile(archive) as zip_file:
        names=zip_file.namelist()
        manifest=json.loads(zip_file.read('sha256.json'))
        if len(names)!=len(set(names)) or set(names)!=set(manifest)|{'sha256.json'}:
            raise ValueError('Manifest discrepancy')
        checked={}
        for name,sha in manifest.items():
            path=(destination/name).resolve()
            if not path.is_relative_to(destination) or path.suffix not in {'.log','.jsonl','.json','.npz'}:
                raise ValueError(name)
            data=zip_file.read(name)
            if hashlib.sha256(data).hexdigest()!=sha: raise ValueError(name)
            if path.exists() and data!=path.read_bytes(): raise FileExistsError(path)
            checked[path]=data
        for path,data in checked.items():
            path.parent.mkdir(exist_ok=True,parents=True)
            if not path.exists():
                with path.open('xb') as stream: stream.write(data)
        index=destination/(archive.stem+'-manifest.json')
        if not index.exists():
            with index.open('x',encoding='utf8') as stream: json.dump(manifest,stream,indent=2)
        elif json.loads(index.read_text(encoding='utf8'))!=manifest: raise FileExistsError(index)
        print('Verified',len(checked),'files in',archive.name)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('sha256',help='Expected digest printed by the export cell')
    p.add_argument('--dest',type=Path,default=Path(__file__).resolve().parent/'results')
    a=p.parse_args()
    ingest(a.archive,a.sha256,a.dest)
