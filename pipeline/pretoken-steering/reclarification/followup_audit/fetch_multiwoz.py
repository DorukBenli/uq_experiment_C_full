"""Download immutable public MultiWOZ 2.2 test files and entity databases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

REVISION = "fe0c8e65cfcd8462bd33c86e35f21addc84ca82b"
ROOT = f"https://raw.githubusercontent.com/budzianowski/multiwoz/{REVISION}/"
SHARED = [
    "data/MultiWOZ_2.2/dialog_acts.json", "db/hotel_db.json",
    "db/restaurant_db.json", "db/attraction_db.json"
]


def fetch(out, split, shared=None):
    out.mkdir(parents=True, exist_ok=True)
    count = 17 if split == "train" else 2
    paths = [f"data/MultiWOZ_2.2/{split}/dialogues_{i:03}.json"
             for i in range(1, count + 1)] + SHARED
    def one(path):
        target = out / Path(path).name
        if not target.exists():
            if shared and path in SHARED and (shared / target.name).exists():
                shutil.copyfile(shared / target.name, target)
            else:
                with urlopen(ROOT + path, timeout=120) as stream:
                    blob = stream.read()
                json.loads(blob)
                target.write_bytes(blob)
        return path, sha256(target.read_bytes()).hexdigest()
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(pool.map(one, paths))
    print(json.dumps(hashes, indent=2))
    (out / "source-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--split", choices=("test", "dev", "train"), default="test")
    parser.add_argument("--shared-dir", type=Path)
    a = parser.parse_args()
    fetch(a.output_dir, a.split, a.shared_dir)
