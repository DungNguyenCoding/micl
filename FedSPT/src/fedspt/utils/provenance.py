"""Numerical identity deliberately excludes queue, plotting and documentation."""
from __future__ import annotations
import platform
from pathlib import Path
from .io import file_sha, digest

NUMERICAL_FOLDERS = ("datasets", "models", "learning", "selection", "reporting", "wireless", "allocation", "evaluation", "simulation", "utils")


def source_manifest():
    package = Path(__file__).resolve().parents[1]
    files = [package / "config.py", package / "methods.py"]
    for folder in NUMERICAL_FOLDERS:
        files.extend(sorted((package / folder).rglob("*.py")))
    result = {str(p.relative_to(package)): file_sha(p) for p in files if p.exists() and p.name != "git_policy.py"}
    return {"sha256": digest(result), "files": result}


def environment():
    import numpy as np
    import torch
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
            "scipy": scipy.__version__, "cuda_build": torch.version.cuda, "platform": platform.platform()}


def save_source_snapshot(root, study, manifest):
    """One deterministic, locked source snapshot per identity, shared by GPU jobs."""
    import io
    import zipfile
    import json
    from .io import atomic_bytes, file_sha, exclusive_lock
    package = Path(__file__).resolve().parents[1]
    relative = f"outputs/{study}/provenance/numerical_{manifest['sha256'][:16]}.zip"
    destination = Path(root) / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(destination.with_suffix('.lock'), blocking=True):
        if not destination.exists():
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                contents={}
                for relative_file, expected in manifest["files"].items():
                    p = package / relative_file
                    if file_sha(p) != expected:
                        raise RuntimeError("Numerical source changed during initialization")
                    contents["src/fedspt/"+relative_file]=p.read_bytes()
                contents["SOURCE_MANIFEST.json"]=json.dumps(manifest,sort_keys=True,indent=2).encode()
                for name,data in sorted(contents.items()):
                    info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
                    info.compress_type=zipfile.ZIP_DEFLATED
                    archive.writestr(info,data)
            atomic_bytes(destination,buffer.getvalue())
        else:
            with zipfile.ZipFile(destination) as archive:
                if json.loads(archive.read('SOURCE_MANIFEST.json')) != manifest:
                    raise ValueError('Existing numerical source snapshot differs')
    return {"path":relative,"sha256":file_sha(destination)}
