"""Verify raw data and split files against results/split_manifest.json.

Usage (from the workspace root):  python src/verify_split.py
Exits non-zero if any SHA256 does not match.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    m = json.loads((ROOT / "results" / "split_manifest.json").read_text(encoding="utf-8"))
    checks = [
        (ROOT / "data" / "raw" / m["dataset"]["filename"], m["dataset"]["sha256"]),
        *[(ROOT / "data" / "processed" / n, h) for n, h in m["output_sha256"].items()],
    ]
    ok = True
    for path, expected in checks:
        actual = sha256_file(path) if path.exists() else "<missing file>"
        match = actual == expected
        ok &= match
        print(f"{'MATCH' if match else 'MISMATCH'}  {path.name}  {actual}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
