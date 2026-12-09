"""Documentation/tooling tests: no dataset, network, CUDA or training imports."""
from pathlib import Path
import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    return obj

def run(*args,cwd=None,ok=True):
    r=subprocess.run([str(x) for x in args],cwd=cwd,capture_output=True,text=True)
    if ok: assert r.returncode==0,(r.stdout,r.stderr)
    return r

def test_frozen_benchmark_integrity():
    tool=module(ROOT/"scripts/analysis/stage41_benchmark.py","doc_benchmark_test")
    rs=tool.load(ROOT/"reports/benchmarks/stage41_dense_v1")
    assert len(rs)==16
    for g,expected in [("P04",56.5575),("P01",58.50),("F04",46.7875),("F02",47.135)]:
        values=[r["final"]["predictive_accuracy_pct"] for r in rs if r["group"]==g]
        assert sum(values)/4==pytest.approx(expected,abs=1e-4)

@pytest.fixture
def repo(tmp_path):
    top=tmp_path/"repo";root=top/"bayesfl";root.mkdir(parents=True)
    run("git","init",top)
    run("git","-C",top,"config","user.name","Local test")
    run("git","-C",top,"config","user.email","test@example.invalid")
    # Prove package data is not swallowed by a parent repository's generic pattern.
    (top/".gitignore").write_text("data/\n")
    shutil.copy2(ROOT/".gitignore",root/".gitignore")
    guard=root/"scripts/maintenance/check_git_payload.py"
    guard.parent.mkdir(parents=True);shutil.copy2(ROOT/"scripts/maintenance/check_git_payload.py",guard)
    return top,root,guard

@pytest.mark.parametrize("relative,ignored",[
    ("src/bayesfl/data/datasets.py",False),
    ("src/bayesfl/stage41/runner.py",False),
    ("data/cifar-10-batches-py/data_batch_1",True),
    ("outputs/run_foo/metrics/global_metrics.csv",False),
    ("outputs/stage41/study/run/metrics/round_metrics.csv",False),
    ("outputs/run_wireless/metrics/wireless_clients.csv",False),
    ("outputs/run_foo/metrics/client_metrics.csv",True),
    ("outputs/run_foo/checkpoints/status.json",True),
    ("outputs/partitions/example.npz",False),
    ("reports/pvifl_paper_repro_v1/r50_cap200/runs/a01/final_state.npz",True),
    ("reports/benchmarks/stage41_dense_v1/runs/P01_s0/final_metrics.json",False),
    ("reports/benchmarks/stage41_dense_v1/source/runner.py",False),
    ("reports/stage41/study/result.zip",True),
    ("logs/stage41/study/controller.log",True),
    ("docs/archive/pre_rebuild_20261209.zip",False),
    ("docs/archive/unreviewed.zip",True),
    ("plots/publication/pvi_accuracy.pdf",False),
    ("plots/stage41/dense_summary/accuracy.png",True),
])
def test_ignore_policy(repo,relative,ignored):
    top,root,_=repo
    path=root/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b"x")
    r=run("git","-C",top,"check-ignore","--no-index","-q","--","bayesfl/"+relative,ok=False)
    assert (r.returncode==0)==ignored,(relative,r.stdout,r.stderr)

def test_guard_checks_index_not_worktree(repo):
    top,root,guard=repo
    f=root/"README.md";f.write_text("x"*2048)
    run("git","-C",top,"add","bayesfl/README.md")
    f.write_text("tiny")
    r=run(sys.executable,"-B",guard,"--staged","--max-mib","0.001",ok=False)
    assert r.returncode==1 and "indexed file" in r.stdout

def test_guard_blocks_force_added_checkpoint(repo):
    top,root,guard=repo
    f=root/"reports/surprise/final_state.npz";f.parent.mkdir(parents=True);f.write_bytes(b"fake")
    run("git","-C",top,"add","-f","bayesfl/reports/surprise/final_state.npz")
    r=run(sys.executable,"-B",guard,"--staged",ok=False)
    assert r.returncode==1 and "Ignored by policy" in r.stdout

def test_outgoing_guard_finds_deleted_historical_blob(repo):
    top,root,guard=repo
    f=root/"README.md";f.write_text("baseline")
    run("git","-C",top,"add","bayesfl/README.md")
    run("git","-C",top,"commit","-m","baseline")
    run("git","-C",top,"branch","remote_base")
    f.write_text("x"*2048)
    run("git","-C",top,"add","bayesfl/README.md")
    run("git","-C",top,"commit","-m","large")
    f.write_text("small now")
    run("git","-C",top,"add","bayesfl/README.md")
    run("git","-C",top,"commit","-m","remove large content")
    r=run(sys.executable,"-B",guard,"--outgoing","--base","remote_base","--max-mib","0.001",ok=False)
    assert r.returncode==1 and "outgoing blob" in r.stdout

def test_queue_preview_is_read_only():
    name="DOCS_V2_PREVIEW_TEST"
    paths=[ROOT/p/"stage41"/name for p in ("outputs","logs","reports")]
    assert not any(p.exists() for p in paths)
    r=run(sys.executable,"-B",ROOT/"scripts/experiments/stage41_queue.py",
        "--plan",ROOT/"scripts/configs/stage41/example_queue.json","--study",name)
    assert "PREVIEW ONLY" in r.stdout
    assert not any(p.exists() for p in paths)

def test_legacy_root_discovery_recognizes_relocated_metadata(tmp_path):
    source=ast.parse((ROOT/"src/bayesfl/main.py").read_text())
    node=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=="_project_root")
    repo=tmp_path/"bayesfl";(repo/"scripts/configs").mkdir(parents=True)
    (repo/"packaging").mkdir();(repo/"packaging/pyproject.toml").write_text("")
    ns={"Path":Path,"__file__":str(repo/"src/bayesfl/main.py")}
    exec(compile(ast.Module(body=[node],type_ignores=[]),"<isolated-root-test>","exec"),ns)
    assert ns["_project_root"]()==repo

def test_active_root_and_docs():
    assert {p.name for p in ROOT.iterdir() if p.is_file() and p.name!=".git"}=={".gitignore","README.md","requirements.txt"}
    assert len(list((ROOT/"docs").rglob("*.md")))>=13
    run(sys.executable,"-B",ROOT/"scripts/maintenance/check_documentation.py","--skip-benchmark")

def test_history_bytes():
    run(sys.executable,"-B",ROOT/"scripts/maintenance/history_docs.py","verify")

def test_relocated_package_discovery_paths():
    text=(ROOT/"packaging/pyproject.toml").read_text()
    assert 'package-dir = {"" = "../src"}' in text
    assert 'where = ["../src"]' in text
    assert (ROOT/"packaging"/"../src/bayesfl/__init__.py").resolve().is_file()
