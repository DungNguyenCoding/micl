"""Small atomic, portable file operations. No implicit result overwrites."""
from __future__ import annotations
import csv
import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_csv(path, rows):
    import io
    rows = list(rows)
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, buf.getvalue().encode())


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def validate_name(name, study=False):
    pattern = r"(?:debug|full)_[a-z0-9][a-z0-9_-]*" if study else r"[a-z0-9][a-z0-9_-]*"
    if not re.fullmatch(pattern, name):
        raise ValueError(f"Invalid {'study' if study else 'run'} name: {name!r}")
    return name


def within(root, relative):
    root = Path(root).resolve()
    p = Path(relative)
    if p.is_absolute():
        raise ValueError("Result paths must be repository-relative")
    dest = (root / p).resolve()
    if not dest.is_relative_to(root):
        raise ValueError("Path escapes repository")
    return dest


@contextmanager
def exclusive_lock(path, blocking=False):
    """Linux/Unix advisory lock; keep lock files instead of unlinking inodes."""
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as e:
            raise RuntimeError(f"Another process holds the lock: {path}") from e
        try:
            yield f
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
