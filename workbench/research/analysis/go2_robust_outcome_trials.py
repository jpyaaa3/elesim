"""Trace the earliest actuator change relative to the measured V2 approach."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_refit_compare import records, compare
from .go2_robust_training_audit import RobustControl, observed_outputs, replay

REPORT = '83521b3cb814614487323c158c0e42c239aff8b63adf441319f9136816c662bd'


def models(root):
    folder=root/'checks/outcome'
    updates=read(checked_path(folder,'updates.json',REPORT))
    return {job:checked_path(folder,job+'.npz',r['actor']) for job,r in updates.items()}


def preview(root):
    paths=models(root)
    report=compare(root,'brake-first')
    traces=records(root,'brake-first',report)
    rows=[]
    for (ident,role),(c,file,before) in traces.items():
        job='xr01' if role=='dr' else 'xr02'
        folder=file.parents[1]
        with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
            feet=z['feet']
        with np.load(file,allow_pickle=False) as z:
            old=dict(z)
        model=folder/'plans'/Path(c['robust']['path']).name
        baseline=replay(old,c,model,feet,return_estimate=True)
        actor=RobustControl(dict(mode='context',path=str(paths[job]),sha256=fingerprint(paths[job])),feet)
        estimate=observed_outputs(old,actor,'context')
        ref=baseline['robust_targets'][:,38:50]
        new=estimate['robust_targets'][:,38:50]
        changed=np.flatnonzero((new!=ref).any(axis=1))
        np.testing.assert_array_equal(new[:c['n']],ref[:c['n']])
        rows.append(dict(batch=folder.name,name=c['name'],job=job,identity=ident,role=role,
                         sha=fingerprint(file),passed=before['passed'],release=c['n'],
                         first=int(changed[0]) if len(changed) else None))
    require(len(rows)==40,'missing public conditions')
    return rows


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    rows = preview(root)
    (root/'checks/outcome/preview.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
