#!/usr/bin/env python3
"""Read-only Git index/history audit; optional non-overwriting pre-commit hook installation."""
from __future__ import annotations
import argparse, os, shlex, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MARKER = "# BAYESFL_PAYLOAD_GUARD_V2"

def git(top, *args, input=None):
    r = subprocess.run(["git", "-C", str(top), *args], input=input, capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace").strip())
    return r.stdout

def index_entries(top, prefix):
    result = []
    for item in git(top, "ls-files", "--stage", "-z", "--", prefix).split(b"\0"):
        if not item: continue
        metadata, path = item.split(b"\t", 1)
        mode, oid, stage = metadata.decode().split()
        if stage != "0": raise RuntimeError("Unmerged index; resolve conflicts before auditing")
        result.append((mode, oid, path.decode("utf-8", "surrogateescape")))
    return result

def sizes(top, oids):
    oids = sorted(set(oids))
    if not oids: return {}
    raw = git(top, "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)",
              input=("\n".join(oids)+"\n").encode())
    result = {}
    for line in raw.decode().splitlines():
        oid, kind, size = line.split()
        result[oid] = (kind, int(size))
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--tracked", action="store_true")
    mode.add_argument("--outgoing", action="store_true")
    p.add_argument("--base", default="origin/main")
    p.add_argument("--max-mib", type=float, default=20.)
    p.add_argument("--install-hook", action="store_true")
    p.add_argument("--write-untrack-plan", type=Path)
    a = p.parse_args()
    if not 0 < a.max_mib < 100: p.error("Choose a positive project limit below 100 MiB")
    top = Path(git(ROOT, "rev-parse", "--show-toplevel").decode().strip()).resolve()
    prefix = ROOT.relative_to(top).as_posix()
    if prefix == ".": prefix = "."
    print("Project:", ROOT, "\nGit root:", top)
    if a.install_hook:
        custom = subprocess.run(["git","-C",str(top),"config","--get","core.hooksPath"],
                                capture_output=True,text=True)
        if custom.returncode == 0:
            raise RuntimeError("core.hooksPath is configured; integrate the guard manually, do not replace it")
        hook_path = Path(git(top, "rev-parse", "--git-path", "hooks/pre-commit").decode().strip())
        if not hook_path.is_absolute(): hook_path = top/hook_path
        if hook_path.exists() and MARKER not in hook_path.read_text(errors="replace"):
            raise RuntimeError(f"Existing hook preserved; integrate manually: {hook_path}")
        rel = (ROOT/"scripts/maintenance/check_git_payload.py").relative_to(top).as_posix()
        script = ("#!/bin/sh\n"+MARKER+"\nset -eu\n"
                  'TOP=$(git rev-parse --show-toplevel)\n'
                  'exec python "$TOP"/'+shlex.quote(rel)+" --staged\n")
        hook_path.parent.mkdir(parents=True, exist_ok=True)
        hook_path.write_text(script)
        hook_path.chmod(0o755)
        print("Installed local pre-commit guard:", hook_path)
        print("Other clones must install their own hook. --no-verify can bypass it.")
        return

    limit = int(a.max_mib*1024*1024)
    bad = []
    if a.outgoing:
        # Check all outgoing repository objects: a remote can reject a blob outside this project too.
        lines = git(top, "rev-list", "--objects", "HEAD", "--not", a.base).decode(
            "utf-8", "surrogateescape").splitlines()
        objects = dict(line.split(" ",1) if " " in line else (line,"(no path)") for line in lines)
        for oid,(kind,size) in sizes(top,objects).items():
            if kind == "blob" and size > limit:
                bad.append(f"{size/1048576:.2f} MiB outgoing blob {objects[oid]} [{oid}]")
        print("History scope: all outgoing repository objects, not only the working directory")
    else:
        entries = index_entries(top, prefix)
        if not a.tracked:
            changed = set(x.decode("utf-8","surrogateescape") for x in git(
                top, "diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z",
                "--", prefix).split(b"\0") if x)
            entries = [x for x in entries if x[2] in changed]
        sizes_by_oid = sizes(top,[x[1] for x in entries])
        ignored = set(x.decode("utf-8","surrogateescape") for x in git(
            top,"ls-files","-ci","--exclude-standard","-z","--",prefix).split(b"\0") if x)
        untrack = []
        for filemode,oid,name in entries:
            kind,size = sizes_by_oid[oid]
            if kind == "blob" and size > limit:
                bad.append(f"{size/1048576:.2f} MiB indexed file {name}")
            if name in ignored:
                bad.append("Ignored by policy but tracked/staged: "+name)
                untrack.append(name)
            if filemode == "160000":
                bad.append("Unexpected nested Git/submodule entry: "+name)
        if a.write_untrack_plan:
            if not a.tracked: p.error("--write-untrack-plan requires --tracked")
            if a.write_untrack_plan.exists(): raise FileExistsError(a.write_untrack_plan)
            a.write_untrack_plan.parent.mkdir(parents=True,exist_ok=True)
            a.write_untrack_plan.write_bytes(b"".join(os.fsencode(n)+b"\0" for n in sorted(untrack)))
            print("Wrote NUL-delimited index-only removal CANDIDATE list:",a.write_untrack_plan)
            print("No index or working file was modified. Review before applying any index removal.")
        print("Inspected index entries:",len(entries))
    for message in bad: print("BLOCK:",message)
    if bad:
        print("FAIL. No simulation file, Git index, commit, or history was changed.")
        raise SystemExit(1)
    print(f"PASS: selected scope has no prohibited/indexed evidence or blob above {a.max_mib:g} MiB.")
if __name__ == "__main__":
    main()
