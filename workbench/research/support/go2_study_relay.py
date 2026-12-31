"""Server-side UR second-seed verification and US public comparison registration."""
from pathlib import Path
import json
import os
import re
import shutil
import sys

from workbench.research.analysis import go2_robust_repeat_public as public
from workbench.research.analysis import go2_robust_repeat_trials as training
from workbench.research.analysis import go2_robust_brake_refit as refit
from workbench.research.experiments.go2_robust_domain import model_key

base=Path(__file__).resolve().parent
root=base/'study'
server=base.parent


def preview():
    for seed in training.SEEDS:
        training.run(root,seed,True)
    folder=root/'ur01'
    plan=refit.read(folder/'plans/ur01.json')
    row=refit.read(folder/'results/dr-1216201.json')[0]
    feet,_=refit.audit._inputs(folder,folder/'plans/ur01.json',{},repeat=True)
    initial=folder/'plans/initial.npz'
    w,v,_=refit.context.load(initial,row['from_sha256'])
    refit._trial(folder,plan[0],row['trajectories'][0],refit.BUDGET,row,initial,feet,w,v,{},repeat=True)
    from workbench.research.analysis.go2_robust_repeat_prefix import run
    run(root,['ur01','ur02'],refit=True)
    print('PREFLIGHT VERIFIED',flush=True)


def retain(job):
    if job not in ('ur03','ur04'):
        raise ValueError(job)
    src=server/job
    dest=root/job
    outputs=src/f'logs/{job}.outputs'
    if not (src/'logs/queue').read_text().splitlines()[-1].startswith('END '+job+' 0 '):
        raise ValueError('training did not finish')
    for f in ['checks/inputs.sha256','plans/initial.npz',f'plans/{job}.json']:
        if public.fingerprint(src/f)!=public.fingerprint(dest/f):
            raise ValueError('unregistered inputs')
    for line in outputs.read_text().splitlines():
        sha,name=line.split()
        if not re.fullmatch(r'results/[A-Za-z0-9_.-]+',name):
            raise ValueError(name)
        path=public.checked_path(src,name,sha)
        target=dest/name
        target.parent.mkdir(exist_ok=True)
        target.hardlink_to(path)
    shutil.copyfile(outputs,dest/'retained.sha256')


def register():
    training.run(root,training.SEEDS[1],False)
    batch=server/'queue-us01'
    if any((server/job).exists() for job in public.JOBS):
        raise FileExistsError('already submitted')
    batch.mkdir()
    shutil.copyfile(base/'go2_study_queue.sh',batch/'go2_study_queue.sh')
    for job in public.JOBS:
        folder=root/job
        (folder/'plans').mkdir(parents=True)
        (folder/'checks').mkdir()
        cases=public.stage(folder)
        if any('physical' in c for c in cases):
            if not all('physical' in c for c in cases) or len({model_key(c) for c in cases})!=1:
                raise ValueError('mixed assemblies')
        if not cases or any(c['split']!='development' for c in cases):
            raise ValueError('wrong cohort')
        (folder/'plans'/(job+'.json')).write_text(json.dumps(cases,indent=1,sort_keys=True,allow_nan=False)+'\n')
        shutil.copytree(base/'worker',folder,copy_function=os.link,dirs_exist_ok=True)
        files=sorted(p.relative_to(folder) for p in folder.rglob('*') if p.is_file())
        (folder/'checks/inputs.sha256').write_text(''.join(
            f'{public.fingerprint(folder/p)}  {p}\n' for p in files))
        print('REGISTER',job,len(cases),flush=True)
    for job in public.JOBS:
        (root/job).rename(server/job)


def release():
    # The verified training outputs remain in their original folder or in the
    # hash-verified local archive. Drop only this relay's temporary hard links.
    for job in ('ur03','ur04'):
        folder=root/job
        for line in (folder/'retained.sha256').read_text().splitlines():
            sha,name=line.split()
            if not re.fullmatch(r'results/[A-Za-z0-9_.-]+',name):
                raise ValueError(name)
            public.checked_path(folder,name,sha).unlink()
    # Only discard exact staging copies after US is live. The original
    # reports and trial archives are still retained by the local verifier.
    for line in (base/'pins').read_text().splitlines():
        sha,name=line.split(maxsplit=1)
        if name.startswith(('study/', 'worker/', 'payload/', 'workbench/')):
            path=base/name
            if path.resolve()!=path or not path.is_relative_to(base) or public.fingerprint(path)!=sha:
                raise ValueError('unexpected relay file')
            path.unlink()


if __name__=='__main__':
    if sys.argv[1]=='retain':
        retain(sys.argv[2])
    else:
        {'preview':preview,'register':register,'release':release}[sys.argv[1]]()
