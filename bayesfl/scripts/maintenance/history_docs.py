#!/usr/bin/env python3
"""Inspect byte-preserved historical documentation; never overwrite the live tree."""
from __future__ import annotations
import argparse, hashlib, json, stat, zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "docs/archive"

def safe_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name:
        raise ValueError(f"Unsafe archive path: {name}")
    return p

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["list", "verify", "show", "search", "extract"])
    parser.add_argument("--path")
    parser.add_argument("--text")
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    index = json.loads((BASE/"INDEX.json").read_text())
    archive = BASE/index["archive"]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != index["archive_sha256"]:
        raise RuntimeError("Archive hash mismatch")
    with zipfile.ZipFile(archive) as z:
        for entry in index["files"]:
            safe_name(entry["path"])
            data = z.read(entry["path"])
            if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Historical bytes changed: {entry['path']}")
        if args.command == "verify":
            print(f"PASS: {len(index['files'])} original documentation files")
        elif args.command == "list":
            for e in index["files"]: print(f"{e['bytes']:9d}  {e['path']}")
        elif args.command == "show":
            if not args.path: parser.error("show requires --path")
            safe_name(args.path)
            print(z.read(args.path).decode("utf-8-sig"))
        elif args.command == "search":
            if not args.text: parser.error("search requires --text")
            for e in index["files"]:
                try: lines = z.read(e["path"]).decode("utf-8-sig").splitlines()
                except UnicodeDecodeError: continue
                for i, line in enumerate(lines, 1):
                    if args.text.casefold() in line.casefold():
                        print(f"{e['path']}:{i}: {line}")
        else:
            if args.destination is None: parser.error("extract requires --destination")
            dest = args.destination.expanduser().resolve()
            if dest == ROOT or ROOT in dest.parents:
                raise ValueError("Extract historical documents outside the active project")
            if dest.exists(): raise FileExistsError(f"Refusing existing destination: {dest}")
            for entry in z.infolist():
                safe_name(entry.filename)
                if stat.S_ISLNK(entry.external_attr >> 16):
                    raise ValueError("Symlink archive member refused")
            dest.mkdir(parents=True)
            for entry in z.infolist():
                out = dest / safe_name(entry.filename)
                if entry.is_dir(): out.mkdir(parents=True, exist_ok=True)
                else:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(z.read(entry.filename))
            print("Extracted preserved historical snapshot:", dest)
if __name__ == "__main__":
    main()
