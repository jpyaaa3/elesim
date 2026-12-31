"""Package only the public repeat experiment and its historical offline verifier."""
from hashlib import sha256
from pathlib import Path
import shutil
from . import go2_study_stage as stage
from ..experiments.go2_robust_repeat_plan import worker

ROOT=stage.ROOT.resolve()
AUDIT=Path("local/go2-1216-audit").resolve()


def inventory(base):
    for p in base.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':
            yield p


def copy(src,dest):
    if not src.is_file() or src.is_symlink() or dest.exists():
        raise ValueError(str(src))
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dest)


def build(out):
    out.mkdir()
    for p in inventory(AUDIT):
        if p.suffix=='.py' or p.is_relative_to(AUDIT/'payload/data/models'):
            copy(p,out/p.relative_to(AUDIT))
    app=Path('payload/runtime/docker/sim/app')
    for p in (app/'elesim_sim').rglob('*.py'):
        if not (out/p).exists():
            copy(p,out/p)
    evidence=out/'study'
    from ..analysis.go2_robust_brake_recheck import parents
    from ..analysis.go2_robust_acceptance_registry import checked_path, read
    files={ROOT/'checks/lift-audit.json',ROOT/'jg05/plans/jg05.json'}
    for i in range(1,5):
        folder=ROOT/f'ur0{i}'
        files.update([folder/'checks/inputs.sha256',folder/'plans/initial.npz',
                      folder/'plans'/f'ur0{i}.json'])
        parent=ROOT/f'xc0{i}'
        report=parent/'checks/training.json'
        prior=read(report)
        files.update([report,checked_path(parent,'results/'+prior['role']+'-v2.npz',
                                           prior['stats']['actor'])])
    for case,path,actor,_ in parents(ROOT):
        if case['split']!='development':
            raise ValueError('unexpected exposure')
        files.update((path,actor))
    for src in sorted(files):
        copy(src,evidence/src.relative_to(ROOT))
    for job in ('ur01','ur02'):
        for name in ('training.json','repeat-prefix.json'):
            copy(ROOT/job/'checks'/name,evidence/job/'checks'/name)
        for actor in (ROOT/job/'results').glob('*-v3.npz'):
            copy(actor,evidence/job/'results'/actor.name)
    for p in (ROOT/'ur01/results').glob('dr-1216201-repeat-p0-s?*.npz'):
        copy(p,evidence/'ur01/results'/p.name)
    copy(ROOT/'ur01/results/dr-1216201.json',evidence/'ur01/results/dr-1216201.json')
    template=stage.ROOT/'xc01'
    for line in (template/'checks/inputs.sha256').read_text().splitlines():
        sha,name=line.split()
        path=Path(name)
        if path.parent==Path('plans'):
            continue
        data=stage.config() if name=='study-config.yaml' else stage.worker(path,template,False)
        if name!='go2_repair_gpu.sh' and sha256(data).hexdigest()!=sha:
            raise ValueError(name)
        if name=='src/go2_robust_context.py':
            data=worker(data)
        if (ROOT/'ur01'/path).read_bytes()!=data:
            raise ValueError('repeat pin mismatch '+name)
        dest=out/'worker'/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
    (out/"worker/study-config.yaml").write_bytes(stage.config())
    for job in ('ur01','ur02','ur03','ur04'):
        for p in inventory(out/'worker'):
            dest=evidence/job/p.relative_to(out/'worker')
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.hardlink_to(p)
    for name in ('go2_study_queue.sh','go2_study_relay.py','go2_study_relay.sh'):
        copy(stage.SUPPORT/name,out/name)
    (out/'pins').write_text(''.join(f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n'
                                     for p in sorted(inventory(out))))


if __name__=='__main__':
    import sys
    build(Path(sys.argv[1]))
