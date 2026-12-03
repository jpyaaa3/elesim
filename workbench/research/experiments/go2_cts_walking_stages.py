"""Run isolated flat-ground specialists sequentially in one scoped Sim GPU allocation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parent
LATERAL = ROOT/'go2_cts_lateral_curriculum.py'
PRIMITIVE = ROOT/'go2_cts_primitive_ppo.py'


def run(stage, program, arguments):
    directory = Path(stage).resolve()
    directory.mkdir()
    with (directory/'run.log').open('x') as log:
        result = subprocess.run([sys.executable,'-u',str(program),*map(str,arguments)],
                                cwd=directory,stdout=log,stderr=subprocess.STDOUT)
    print(stage, 'exit', result.returncode, flush=True)
    if result.returncode:
        raise RuntimeError(f'{stage} failed; see {directory}/run.log')
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left',required=True,type=Path)
    args = parser.parse_args()
    calibration = ['--calibrate','--feedback-gain',1.2]
    summary = {}

    for direction,side in [(1,'left'),(-1,'right')]:
        base = ['--direction',direction,*calibration]
        candidate = args.left.resolve() if direction == 1 else None
        if candidate is None or not all(torch.load(candidate,map_location='cpu',weights_only=False)['flags']):
            train = [*base,'--reward-landings','--fit-step-clock','--blocks',6]
            if candidate is not None:
                train.extend(['--candidate',candidate])
            candidate = run(side,LATERAL,train)/'accepted.pt'
        ck = torch.load(candidate,map_location='cpu',weights_only=False)
        summary[side] = dict(checkpoint=str(candidate),flags=ck['flags'])
        validation = run(side+'-seed83',LATERAL,[*base,'--candidate',candidate,'--verify-seed',83])
        summary[side]['verification'] = json.loads((validation/'verification.json').read_text())
        Path('results.json').write_text(json.dumps(summary,indent=2))
        print(side,summary[side],flush=True)

    for case,name in [(4,'pivot-left'),(5,'pivot-right'),(7,'trim-back'),
                      (8,'trim-left'),(9,'trim-right'),(6,'trim-forward'),(0,'forward')]:
        stage = run(name,PRIMITIVE,['--case',case,'--blocks',4])
        candidates = sorted(stage.glob('update-*.pt'),key=lambda p:int(p.stem.split('-')[1]))
        if (stage/'fall.json').exists():
            summary[name] = dict(flags={'stable':False},fall=str(stage/'fall.json'))
            Path('results.json').write_text(json.dumps(summary,indent=2))
            continue
        saved = torch.load(candidates[-1],map_location='cpu',weights_only=False)
        summary[name] = dict(checkpoint=str(candidates[-1]),flags=saved['flags'])
        if all(saved['flags'].values()):
            audit = run(name+'-seed83',PRIMITIVE,['--case',case,'--resume',candidates[-1],'--verify-seed',83])
            summary[name]['verification'] = json.loads((audit/'verification.json').read_text())
        Path('results.json').write_text(json.dumps(summary,indent=2))
        print(name,summary[name],flush=True)

    for seed in (71,83):
        run(f'combined-seed{seed}',ROOT/'go2_cts_walking_replay.py',
            ['--stages',Path('results.json').resolve(),'--seed',seed])


if __name__ == '__main__':
    main()
