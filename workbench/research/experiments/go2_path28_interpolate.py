"""Backtrack the parameter changes learned by PPO toward its path-qualified reference."""
import argparse
import json
from pathlib import Path

import numpy as np

from go2_knee_entry import build_knee_trial, check_standing_entries, standing_entries
from go2_knee_yaw_center import measure_centered
from go2_path28_refine import ANGLES, BATCH, CYCLES, boundary_error, finish, scores


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    root=args.run
    settings=json.loads((root/'settings.json').read_text())
    with np.load(root/'selection.npz') as d:
        decision=json.loads((root/'decision.json').read_text())
        i=decision['index']
        if decision['selection_pass'] or (d['keep'][i] and
                (d['rows'][i][:,ANGLES].max(0)<d['rows'][0][:,ANGLES].max(0)).all()):
            return
    out=root/'interpolation'
    out.mkdir(exist_ok=False)
    with np.load(settings['source']) as d:
        source=dict(d)
    with np.load(Path(settings['prior'])/'path-selection.npz') as d:
        base=d['coeff'][28]
        kp,kd=(np.full(BATCH,d[k][28]) for k in ('kp','kd'))
        original=d['rows'][28]
    candidates=[base]
    origins=[]
    # Five fixed step fractions per update; directions are chosen only on training starts.
    for u in range(1,7):
        with np.load(root/f'ppo-{u}.npz') as d:
            order=scores(d['rows'],d['side'])[0]
            i=int(order[order!=0][0])
            direction=d['coeff'][i]-base
            for scale in (.001,.008,.04,.15,.50):
                candidates.append(base+scale*direction)
                origins.append((u,i,scale))
    candidates.append(base+.002*direction)
    origins.append((6,i,.002))
    (out/'origins.json').write_text(json.dumps(origins))
    trial=build_knee_trial(source,standing_entries(source,'select'),BATCH)
    entries=check_standing_entries(trial)

    def measure(label,c,record=False):
        rows,rewards,net,center=measure_centered(trial,c,kp,kd,CYCLES,record=record,record_lanes=8)
        side=boundary_error(trial)
        order,keep,passed,loss=scores(rows,side)
        np.savez(out/f'{label}.npz',coeff=c,rows=rows,side=side,net=net,center=center,keep=keep,passed=passed,loss=loss)
        return rows,side,order,rewards

    c=np.stack(candidates)
    rows,side,order,_=measure('selection',c)
    np.testing.assert_allclose(rows[0],original,rtol=0,atol=1e-6)
    finish(out,c,rows,side,order,trial,source,kp,kd,entries,measure)


if __name__=='__main__':
    main()
