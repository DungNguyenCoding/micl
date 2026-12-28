"""Run scripts from any working directory without an editable installation."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

# Direct script execution adds scripts/<group> to sys.path. Those CLI
# directories are not importable libraries: profile.py and queue.py can
# otherwise shadow the standard library when torch/torchvision imports them.
# Every supported wrapper imports this bootstrap before importing dependencies.
_SCRIPTS = ROOT / "scripts"
sys.path[:] = [entry for entry in sys.path
               if not isinstance(entry, str)
               or not Path(entry or os.curdir).resolve().is_relative_to(_SCRIPTS)]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

def argv_with_root():
    args=sys.argv[1:]
    return args if any(a=="--root" or a.startswith("--root=") for a in args) else ["--root",str(ROOT),*args]
