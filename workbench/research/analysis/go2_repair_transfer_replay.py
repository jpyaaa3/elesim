"""Replay the first MPPI-to-CTS motor output at two observation precisions.

Run in the development attachment with the maintained Torch actor. Trial
files provide observations and last effort only. No simulator is started.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.analysis.go2_repair_transfer import load, write


def first_output(a, predict, actor, transfer, leg_order, dtype):
    first = np.flatnonzero(a['owner'] == 2)
    if not len(first):
        return None
    j = int(first[0])
    rows, writes = a['rows'], a['write']
    if (j < 1 or a['owner'][j-1] != 1 or writes[j-1:j+1, 1].any()
            or a['phase'][j+1] != 'travel' or a['u'][j, 2]):
        raise ValueError('First CTS output is not a direct manual transition')
    gait = SimpleNamespace(frames=np.zeros((1, 5, 45), np.float32),
                           action=np.zeros((1, 12)), diagonal_actor=actor)
    # Measured wait progression includes pauses in eligibility and skipped
    # requests. Do not count inferences made by a separate shadow actor.
    prime = [i for i in range(j) if a['wait'][i] % 2 and
             (i == 0 or a['wait'][i] > a['wait'][i-1])]
    if a['wait'][j-1] % 2 == 0:
        prime.append(j)
    for step, i in enumerate(prime + [j]):
        sample = SimpleNamespace(
            rot=Rotation.from_euler('xyz', np.deg2rad(rows[[i], 4:7])).inv(),
            omega=rows[[i], 17:20], q=rows[[i], 20:32].astype(dtype),
            dq=rows[[i], 32:44].astype(dtype))
        command = np.array([[rows[i, 56], 0., 0.]])
        # The admission tick can also have a final priming inference.
        # Only the last actor invocation uses the newly registered origin.
        if step == len(prime):
            command[0, 0] *= 1.09
            command[0, 2] = np.clip(-.1*sample.omega[0, 2], -.55, .55)
        predict(gait, sample, command, False)
    demand = 20.*(gait.cts-sample.q)-.5*sample.dq
    tau = np.clip(demand, np.clip(23.5*(-1.-sample.dq/30.), -23.5, 0.),
                  np.clip(23.5*(1.-sample.dq/30.), 0., 23.5))
    handover = transfer()
    handover.previous = writes[j-1, 7:]
    handover.blend = 4
    actual = handover.effort(tau[0, leg_order], sample.dq[0, leg_order])
    return j, float(abs(actual-writes[j, 7:]).max())


def main():
    import torch
    from elesim_sim.robot.go2.home_gait.diagonal import predict
    from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER
    from elesim_sim.robot.go2.home_gait.transfer import MovingTransfer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    actor_path = Path(__file__).resolve().parents[3]/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/diagonal_cts.pt'
    digest = sha256(actor_path.read_bytes()).hexdigest()
    actor = torch.jit.load(str(actor_path), map_location='cpu').eval()
    results = []
    for path in sorted(args.root.glob('transfer-*.npz')):
        a = load(path)
        if not (a['owner'] == 2).any():
            continue
        pins = json.loads(str(a['pins']))
        if digest not in [v for k, v in pins.items() if k.endswith('/diagonal_cts.pt')]:
            raise ValueError(f'Different actor in {path}')
        row = dict(name=path.stem)
        for dtype in (np.float32, np.float64):
            tick, error = first_output(a, predict, actor, MovingTransfer, LEG_ORDER, dtype)
            row['tick'] = tick
            row[dtype.__name__+'_max_nm'] = error
        results.append(row)
        print(row)
    if not results:
        raise ValueError('No direct CTS entry to replay')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, results)


if __name__ == '__main__':
    main()
