"""Compare stationary admission on a fixed XY lattice, then replay new choices in Genesis."""
import json
from pathlib import Path
import numpy as np
from elesim_pilot.mobile_manipulation.base_planner import BasePlanner, inflated_errors
from elesim_pilot.mobile_manipulation.contracts import Settings, TargetEstimate
from elesim_pilot.reconstruction.hug import HugModel
from .data import OUT, write


def prepare(folder):
    model = HugModel(Path('payload/data/policies/hug-d100'))
    s = Settings()
    planner = BasePlanner(model, None, None, np.eye(4), .3, s)
    allowance = s.min_position_error_m+s.hug_drift_error_m
    points = [(x,y) for x in range(-190,-69,15) for y in range(145,326,15)]
    probes = inflated_errors(allowance*1000)
    prior = model.solve_many(np.concatenate([xy+probes for xy in points]))
    rows, log = [], []
    for i, (x, y) in enumerate(points):
        old = planner._robust_branch(prior[i*len(probes):(i+1)*len(probes)])
        target = TargetEstimate('d100', [(y-planner.offset)/1000, -x/1000, .55], [0,0,1],
                                .1, s.min_position_error_m, 0., 1, (), np.empty((0,3)))
        row = planner.robust_solution(target, np.zeros(3), allowance)
        log.append(dict(xy=[x,y], old=old is not None, selected=row and row['point']))
        if row:
            delta = np.subtract([x,y],row['xy_mm'])
            rows.append(dict(row, actual_xy_mm=[x,y], radius_mm=float(np.linalg.norm(delta)),
                             angle_deg=float(np.degrees(np.arctan2(delta[1],delta[0]))%360),
                             old_admitted=old is not None))
    write(folder, rows, model.meta, np.stack([model.commands(r) for r in rows]))
    (folder/'inverse.json').write_text(json.dumps(log))
    (folder/'sparse').touch()
    (folder/"planted").touch()
    print(len(points), sum(r['old'] for r in log), len(rows), len({r['point'] for r in rows}))


if __name__ == '__main__':
    prepare(OUT/'inverse-test')
