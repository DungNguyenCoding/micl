"""50,000,000-byte staged-blob limit and generated-result classification."""
from pathlib import PurePosixPath
import subprocess

LIMIT=50_000_000


def forbidden(path):
    p=PurePosixPath(path);parts=p.parts
    if any(x in parts for x in ('checkpoints','local_only','__pycache__','.runtime')):
        return 'local-only artifact'
    if p.suffix in ('.pt','.pth','.ckpt','.tmp','.lock','.pid'):
        return 'checkpoint/cache/runtime file'
    if parts and parts[0]=='data' and path!='data/README.md':
        return 'downloaded data/cache'
    if parts and parts[0]=='plots' and path!='plots/README.md':
        return 'regenerable figure'
    if parts and parts[0] in ('outputs','logs','reports'):
        if len(parts)==2 and parts[1]=='README.md':return None
        if len(parts)<2 or not parts[1].startswith('full_'):
            return 'generated study is not full_'
    return None


def staged_violations(root):
    cmd=subprocess.run(['git','ls-files','--stage','-z'],cwd=root,capture_output=True,check=True)
    violations=[];count=0
    for item in cmd.stdout.split(b'\0'):
        if not item:continue
        meta,rawpath=item.split(b'\t',1);mode,oid,stage=meta.decode().split()
        path=rawpath.decode('utf8',errors='surrogateescape');count+=1
        if stage!='0':violations.append((path,'unresolved index conflict'));continue
        if mode=='120000':violations.append((path,'symlink not permitted in committed portable package'));continue
        why=forbidden(path)
        if why:violations.append((path,why))
        size=int(subprocess.check_output(['git','cat-file','-s',oid],cwd=root))
        if size>LIMIT:violations.append((path,f'staged blob {size} bytes exceeds {LIMIT}'))
    return count,violations
