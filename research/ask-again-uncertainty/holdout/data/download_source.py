"""Download pinned public SituatedQA temporal JSONL files once and verify LF digests."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = '1ef854512fe0f692ca55f92ff2feedf3d7612eda'
SHA = {'test':'4188a381aba574a3c964dfdf9f7a69fad4999c9fc6f9a6534fec6dcc731c66a6',
       'dev':'d1e5bc51a1e775ed7ea569ff76368c0f54d180b49e81c251a22ff3dc7d57a8b7',
       'train':'e9d837cb75fd1fa35a1609e6397b20ab0ba2f73bda524e2ed8f5a41cab8c1084'}
out = Path(__file__).resolve().parent/'source'
out.mkdir(exist_ok=True)
for split, expected in SHA.items():
    path = out/f'temp.{split}.jsonl'
    if path.exists(): data = path.read_bytes()
    else:
        url = f'https://raw.githubusercontent.com/mikejqzhang/SituatedQA/{REVISION}/data/qa_data/temp.{split}.jsonl'
        with urlopen(url,timeout=60) as response: data=response.read()
        actual = hashlib.sha256(data.replace(b'\r\n',b'\n')).hexdigest()
        if actual != expected: raise ValueError(f'digest mismatch for {split}: {actual}')
        with path.open('xb') as f: f.write(data)
    actual=hashlib.sha256(data.replace(b'\r\n',b'\n')).hexdigest()
    if actual != expected: raise ValueError(f'digest mismatch for existing {split}: {actual}')
    print(split,len(data),actual,flush=True)
