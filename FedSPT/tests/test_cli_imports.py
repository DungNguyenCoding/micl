"""Regression: CLI wrappers must not shadow Python standard-library modules."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("group", ["tools", "experiments"])
def test_bootstrap_preserves_stdlib_imports(group):
    root = Path(__file__).resolve().parents[1]
    code = r"""
import sys
from pathlib import Path
root = Path(sys.argv[1])
# Reproduce the path order of the supported direct-entry CLI wrappers.
sys.path[:0] = [str(root / 'scripts'), str(root / 'scripts' / sys.argv[2])]
import _bootstrap
import cProfile
import profile
import queue
assert callable(profile.run)
assert callable(cProfile.run)
assert hasattr(queue, 'Queue')
for module in (profile, queue, cProfile):
    assert not Path(module.__file__).resolve().is_relative_to(root / 'scripts')
"""
    subprocess.run([sys.executable, "-B", "-c", code, str(root), group],
                   cwd=root, check=True, capture_output=True, text=True)
