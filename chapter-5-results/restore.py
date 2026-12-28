"""Read the frozen December 26 checkpoint without running any experiments."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIGEST, NAME = (HERE / "SHA256SUMS.txt").read_text(encoding="utf-8").split()
DEFAULT = Path.home() / "uq-experiment-archives" / "uq_experiment_C_full" / "2026-12-26" / NAME
STUDY = "research/chapter-5/"


def sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def save(path, source, expected):
    """Accept identical files on a second run and never replace local edits."""
    if path.exists():
        with path.open("rb") as current:
            if sha256(current) != expected:
                raise SystemExit(f"Existing file differs, left untouched: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        try:
            shutil.copyfileobj(source, output)
        except BaseException:
            output.close()
            path.unlink()
            raise


def export_test(archive):
    # Preserve complete source records, including answer keys, for inspection.
    from io import BytesIO

    rows = BytesIO()
    families = set()
    count = 0
    with archive.open(STUDY + "build/provenance.jsonl") as records:
        for line in records:
            row = json.loads(line)
            if row["split"] == "test":
                rows.write(line)
                families.add(row["family"])
                count += 1
    if (len(families), count) != (1621, 7016):
        raise SystemExit("Unexpected test split in the checkpoint.")
    path = HERE / "test.jsonl"
    rows.seek(0)
    save(path, rows, hashlib.sha256(rows.getbuffer()).hexdigest())
    print(f"{path}  ({len(families):,} families, {count:,} variants)")


def restore(archive, folder):
    inventory = json.loads(archive.read("chapter-5-results/inventory.json"))
    prefix = STUDY + folder + "/"
    base = ROOT / STUDY / folder
    files = [name for name in inventory if name.startswith(prefix)]
    for name in files:
        path = ROOT / name
        if not path.resolve().is_relative_to(base):
            raise SystemExit(f"Path outside the requested folder: {path}")
        with archive.open(name) as source:
            save(path, source, inventory[name])
    print(f"{base}  ({len(files):,} files)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["test", "build", "runs"])
    parser.add_argument("--archive", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error(f"Cannot find {args.archive}. Use --archive PATH to supply the saved ZIP.")
    with args.archive.open("rb") as stream:
        if sha256(stream) != DIGEST:
            raise SystemExit("Wrong ZIP or SHA-256 mismatch. No files were written.")
        with zipfile.ZipFile(stream) as archive:
            if args.part == "test":
                export_test(archive)
            else:
                restore(archive, args.part)


if __name__ == "__main__":
    main()
