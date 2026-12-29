"""SHA-256 manifest builder and verifier for PC-2359."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, refuse_optimized_python, write_canonical_json

refuse_optimized_python()

MANIFEST_PATH = ROOT / "manifest.json"
EXCLUDE = {"manifest.json", "check_output.txt"}


def iter_tracked_files() -> list[Path]:
    files = []
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if ".git" in rel.parts or "__pycache__" in rel.parts:
            continue
        if not p.is_file():
            continue
        if rel.as_posix() in EXCLUDE:
            continue
        files.append(p)
    return files


def sha256_bytes(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def build() -> dict:
    entries = {}
    for p in iter_tracked_files():
        rel = p.relative_to(ROOT).as_posix()
        digest, nbytes = sha256_bytes(p)
        entries[rel] = {"sha256": digest, "bytes": nbytes}
    return {"problem": "PC-2359", "file_count": len(entries), "files": entries}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.build:
        m = build()
        write_canonical_json(MANIFEST_PATH, m)
        print(f"MANIFEST_BUILT files={m['file_count']}")
    else:
        assert MANIFEST_PATH.exists(), "Missing manifest.json"
        saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        live = build()
        assert saved == live, f"Manifest mismatch: saved={saved['file_count']} live={live['file_count']}"
        print(f"MANIFEST_VERIFY=PASS files={live['file_count']}")


if __name__ == "__main__":
    main()
