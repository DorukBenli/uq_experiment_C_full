"""Verify a Colab export and install just its files under the local runs folder.

Reads a specific archive directly from the browser download directory. Checks
its expected digest, names and sizes before extracting. Never runs its contents.
"""
import argparse
import json
import re
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    dig = sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024**2), b""):
            dig.update(block)
    return dig.hexdigest()


def restore(archive, expected, out=ROOT / "runs"):
    if file_hash(archive) != expected:
        raise ValueError("Check the download and expected SHA-256")
    dest = out.resolve()
    with ZipFile(archive) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Duplicate archive paths")
        inventory = json.loads(z.read("inventory.json"))
        if set(z.namelist()) != {"inventory.json", *inventory}:
            raise ValueError("File list inconsistent")
        if sum(x.file_size for x in z.infolist()) > 12 * 1024**3:
            raise ValueError("Archive exceeds expected experiment size")
        operations = []
        for name, expected_file in inventory.items():
            path = PurePosixPath(name)
            if (not re.fullmatch(r"[a-zA-Z0-9./_-]+", name) or path.is_absolute()
                    or ".." in path.parts or any(q.startswith(".") for q in path.parts)):
                raise ValueError("Unexpected path")
            if path.suffix not in (".json", ".jsonl", ".npz", ".npy", ".log", ".csv", ".gz",
                                    ".txt", ".parquet", ".pt", ".md", ".png", ".svg", ".sqlite"):
                raise ValueError(f"Unexpected experiment file {name}")
            target = (dest / path).resolve()
            if dest not in target.parents:
                raise ValueError("Destination outside run directory")
            if target.is_file():
                if file_hash(target) != expected_file:
                    raise ValueError("Conflicting result " + str(target))
                continue
            operations.append((name, target, expected_file))
        for name, target, expected_file in operations:
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(target.suffix + ".incomplete")
            dig = sha256()
            with z.open(name) as src, temp.open("wb") as dst:
                for chunk in iter(lambda: src.read(2**20), b""):
                    dig.update(chunk)
                    dst.write(chunk)
            if dig.hexdigest() != expected_file:
                raise ValueError("Unverified member " + name)
            temp.replace(target)
    print(archive.name, "verified", len(inventory), "members, installed", len(operations))
    return inventory


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("digest")
    options = p.parse_args()
    restore(options.archive, options.digest)
