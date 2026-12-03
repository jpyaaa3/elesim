"""Drive the installed-sim candidate through MPC -> CTS -> MPC without respawn."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import go2_flat_ab as ab


def trial(resources, posture):
    scene, robot, legs, _, _, base, _ = resources
    ab.reset_case(*resources, ab.POSES[posture])
    if base._flat_cts is None or not base._flat_cts.enabled:
        raise RuntimeError('CTS must be enabled by the installed test configuration')
    from unittest.mock import patch
    # Respawn is legitimate between test cases only. Catch even a no-op reset.
    with patch.object(base, 'reset_locomotion', side_effect=AssertionError('base reset')), \
         patch.object(base._controller, 'reset', side_effect=AssertionError('MPC reset')):
        return drive(scene, robot, legs, base, posture)


def drive(scene, robot, legs, base, posture):
    trace = []
    events = []
    previous = None
    for tick in range(1500):
        command = (.08 if 120 <= tick < 400 or 900 <= tick < 1120 else
                   .5 if 400 <= tick < 750 else 0.)
        if posture == 'capture' and 750 <= tick < 900:
            command = .08
        base.set_planar_velocity(command, 0, 0)
        def state():
            return np.r_[ab.array(robot.get_pos()), ab.array(robot.get_quat()),
                         ab.array(robot.get_vel()), ab.array(robot.get_ang()),
                         ab.array(robot.get_dofs_position(dofs_idx_local=legs)),
                         ab.array(robot.get_dofs_velocity(dofs_idx_local=legs))]
        before = state()
        base.step()
        owner = 'cts' if base._flat_cts.active else 'mpc'
        if owner != previous:
            events.append(dict(tick=tick,owner=owner,stage=base.locomotion_stage,
                               physical_jump=float(np.max(abs(state()-before)))))
            previous = owner
        scene.step()
        base.capture_physics_contacts()
        trace.append(np.r_[before, tick, command, int(owner=='cts')])
        if base.fault_reason:
            break
    data = np.asarray(trace)
    rotation = Rotation.from_quat(data[:, [4,5,6,3]])
    body_speed = rotation.inv().apply(data[:,7:10])
    result = dict(posture=posture, events=events, fault=base.fault_reason,
                  final_stage=base.locomotion_stage, ticks=len(data),
                  max_tilt_deg=float(np.rad2deg(np.arccos(np.clip(rotation.as_matrix()[:,2,2],-1,1))).max()),
                  pre_mpc_vx=float(body_speed[300:400,0].mean()),
                  cts_vx=float(body_speed[600:750,0].mean()) if len(data)>750 else None,
                  resumed_mpc_vx=float(body_speed[1020:1120,0].mean()) if len(data)>1120 else None,
                  final_planar_speed=float(np.linalg.norm(body_speed[-25:,:2],axis=1).mean()))
    np.savez_compressed(f'handoff-{posture}.npz',trace=data)
    Path(f'handoff-{posture}.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)
    return (not result['fault'] and result['ticks']==1500 and result['final_stage']=='stand'
            and [e['owner'] for e in events]==['mpc','cts','mpc']
            and all(e['physical_jump']==0 for e in events)
            and result['cts_vx']>.1 and result['resumed_mpc_vx']>0
            and result['final_planar_speed']<.01)


if __name__=='__main__':
    resources = ab.build_scene()
    results = [trial(resources, posture) for posture in ab.POSES]
    raise SystemExit(0 if all(results) else 1)
