"""Reclaim only verified replicas of completed GPU1 study trajectories."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import zipfile

ROOT=Path('workbench/evidence/generated/go2-robust-1216g1')
SSH=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15',
     '-o','ProxyCommand=python3 -m workbench.research.support.ssh_mss_proxy %h %p',
     'hckang@100.74.222.24','python3 -']


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replicas(folder):
    job=folder.name
    if not re.fullmatch('[a-z]{2}[0-9]{2}',job) or folder.resolve()!=folder.absolute():
        return
    queue=folder/'logs/queue'
    manifest=folder/'logs'/(job+'.outputs')
    if not all(f.is_file() and f.resolve()==f.absolute() for f in (queue,manifest)):
        return
    if not queue.read_text().splitlines()[-1].startswith('END '+job+' 0 '):
        return
    files={}
    for line in manifest.read_text().splitlines():
        sha,name=line.split()
        if not re.fullmatch('[0-9a-f]{64}',sha) or not re.fullmatch('results/[A-Za-z0-9_.+-]+',name):
            raise ValueError('unrecognized output '+name)
        f=folder/name
        if f.resolve()!=f.absolute() or not f.is_file() or digest(f)!=sha:
            raise ValueError('local mismatch '+name)
        if not name.endswith('.npz'):
            continue
        with zipfile.ZipFile(f) as z:
            fields=set(z.namelist())
        if {'rows.npy','write.npy','case.npy'}<=fields or (
                name.endswith('.credit.npz') and {'reward.npy','empty.npy'}<=fields):
            files[name]=sha
    if files:
        return dict(queue=digest(queue),manifest=digest(manifest),files=files)


# This runs in the account's dedicated remote study only. Never follow a link
# or remove a directory, model, checkpoint, plan, log or unregistered file.
REMOTE=r"""
import hashlib,json,os,re,shutil
from pathlib import Path
root=Path.home()/'ws/newsim/diagnostics/go2-repair-robust-1216g1'
if root.resolve()!=root or not root.is_dir():
    raise RuntimeError('wrong study root')
def valid(p,h):
    return (p.resolve()==p and p.is_file() and p.stat().st_nlink==1
            and hashlib.sha256(p.read_bytes()).hexdigest()==h)
for job,record in jobs.items():
    if not re.fullmatch('[a-z]{2}[0-9]{2}',job):
        raise ValueError('invalid job')
    folder=root/job
    queue=folder/'logs/queue'
    manifest=folder/'logs'/(job+'.outputs')
    if not (valid(queue,record['queue']) and valid(manifest,record['manifest'])
            and queue.read_text().splitlines()[-1].startswith('END '+job+' 0 ')):
        print(json.dumps(dict(job=job,skip='missing or different completion logs')),flush=True)
        continue
    entries={name:sha for sha,name in (line.split() for line in manifest.read_text().splitlines())}
    ready=[]
    bad=[]
    for name,sha in record['files'].items():
        if (not re.fullmatch(r'results/[A-Za-z0-9_.+-]+\.npz',name)
                or re.search(r'-v[0-9]+\.npz$',name) or entries.get(name)!=sha):
            raise ValueError('not a registered trajectory')
        f=folder/name
        if not f.exists() and not f.is_symlink():
            continue
        if not valid(f,sha):
            bad.append(name)
            continue
        ready.append((f,f.stat()))
    n=amount=blocks=0
    if not bad:
        for f,st in ready:
            current=f.lstat()
            if current.st_ino!=st.st_ino or current.st_ctime_ns!=st.st_ctime_ns:
                raise RuntimeError('replica changed')
            if apply:
                f.unlink()
            n+=1
            amount+=st.st_size
            blocks+=512*st.st_blocks
    print(json.dumps(dict(job=job,files=n,bytes=amount,allocated=blocks,bad=bad,
          free=shutil.disk_usage(root).free)),flush=True)
"""


def sweep(apply,done):
    jobs={}
    for f in sorted(ROOT.glob('????/logs/????.outputs')):
        folder=f.parents[1]
        if f.stem!=folder.name or folder.name in done:
            continue
        try:
            selected=replicas(folder)
        except (ValueError,OSError,zipfile.BadZipFile,IndexError) as exc:
            print('HOLD',folder.name,exc,flush=True)
            continue
        if selected:
            jobs[folder.name]=selected
    if not jobs:
        return
    script='jobs='+repr(jobs)+'\napply='+str(apply)+'\n'+REMOTE
    proc=subprocess.run(SSH,input=script,text=True,stdout=subprocess.PIPE,timeout=180)
    with (ROOT/'logs/reclaim.jsonl').open('a') as log:
        for line in proc.stdout.splitlines():
            row=json.loads(line)
            row.update(applied=apply,stamp=datetime.now().astimezone().isoformat(),
                       manifest=jobs[row['job']]['manifest'])
            print(json.dumps(row),file=log,flush=True)
            if not row.get('bad') and not row.get('skip'):
                done.add(row['job'])
            print(row['job'],row.get('files'),row.get('bytes'),row.get('skip',row.get('bad')),flush=True)
    proc.check_returncode()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    done=set()
    with (ROOT/'checks/reclaim.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                sweep(args.apply,done)
            except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
                if not args.watch:
                    raise
                print('RETRY',exc,flush=True)
            if not args.watch:
                break
            time.sleep(45)
