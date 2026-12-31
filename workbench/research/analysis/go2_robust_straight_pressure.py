"""Compare the first corrected motor write with the following solved contacts."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_straight import NAMES, contact_travel, first, save
from .go2_robust_straight_probes import LEG, leg_jacobians, pressure_map, require, state


def measure(z):
    c = json.loads(str(z['case']))
    rows = z['rows'][c['n']:]
    pressure = z['r_pred_contact'][:,:,4:7]
    np.testing.assert_allclose(pressure[:,:,2],rows[1:,10:14],atol=1.e-4,rtol=1.e-5)
    xy = pressure[:,:,:2]
    normal = pressure[:,:,2]
    ratio = np.divide(abs(xy).sum(2), normal, out=np.zeros_like(normal), where=normal>5.)
    feet = rows[:,44:56].reshape(-1,4,3)
    slip = contact_travel(rows[:,10:14],feet)
    return rows, pressure, feet, slip, ratio


def reaction(observation, change):
    """Predicted ground response of the first leg correction, world frame."""
    s = state(observation)
    jac = s.rot.inv()[0].as_matrix()@leg_jacobians(s.q[0])
    f = -(pressure_map(jac)@change[LEG].reshape(4,3,1))[...,0]
    return f*(s.loads[0]>5.)[:,None]


def impulse_pair(control, probe):
    base, ground, *_ = measure(control)
    rows, contacts, *_ = measure(probe)
    idx = first((probe['r_pred_axis'][:,8]!=0.).any(1))
    require(idx is not None, 'expected a nonzero first command')
    np.testing.assert_array_equal(base[:idx+1],rows[:idx+1])
    np.testing.assert_array_equal(control['r_pred_axis'][idx,0],probe['r_pred_axis'][idx,0])
    change = probe['r_pred_axis'][idx,9]
    predicted = reaction(rows[idx],change)
    observed = contacts[idx]-ground[idx]
    scale = np.linalg.norm(observed)*np.linalg.norm(predicted)
    out = dict(name=json.loads(str(probe['case']))['name'],command_tick=idx,contact_tick=idx+1,
               force_direction_cosine=float((observed*predicted).sum()/scale) if scale>0. else None,
               response_error_N=float(np.linalg.norm(predicted-observed)))
    lever = rows[idx,44:56].reshape(4,3)-rows[idx,1:4]
    for name, value in (('predicted',predicted),('observed',observed)):
        out[name+'_yaw_Nm'] = np.cross(lever,value).sum(0)[2]
        for axis, total in zip('xyz',value.sum(0)):
            out[name+'_'+axis+'_N'] = total
    return out


def events(z):
    rows, contacts, feet, slip, ratio = measure(z)
    desc = json.loads(str(z['case']))
    for i, leg in enumerate(NAMES):
        first_slip = first(slip[:,i]>10.)
        first_limit = first(ratio[:,i]>=.7999)
        peak = int(np.argmax(slip[:,i]))
        out = dict(name=desc['name'], leg=leg, first_slip_tick=first_slip,
                   first_friction_limit_tick=None if first_limit is None else first_limit+1,
                   at_friction_limit=int((ratio[:,i]>=.7999).sum()),peak_tick=peak,
                   peak_mm=slip[peak,i],peak_ratio=float(ratio[:,i].max()))
        for key, t in (('first',first_slip),('peak',peak)):
            if t is None or t<1:
                continue
            u = z['r_pred_axis'][t-1]
            for field, v in zip('xyz',contacts[t-1,i]):
                out[key+'_'+field+'_N'] = v
            out[key+'_ratio'] = ratio[t-1,i]
            out[key+'_step_mm'] = 1000.*np.linalg.norm(feet[t,i,:2]-feet[t-1,i,:2])
            for j, joint in enumerate(('hip','thigh','calf')):
                out[key+'_'+joint+'_native_Nm'] = u[3,i+4*j]
                out[key+'_'+joint+'_room_Nm'] = u[4,i+4*j]
                out[key+'_'+joint+'_added_Nm'] = u[9,i+4*j]
        yield out


def run(root,out):
    plan = json.loads((root/'plans'/(root.name+'.json')).read_bytes())
    controls = [c for c in plan if c['r_robust_predictive']==0]
    require(len(controls)==6 and len(plan)==18,'incomplete paired motor test')
    pairs, by_foot = [], []
    for c in controls:
        base = c['name']
        with np.load(root/'results'/(base+'.npz'),allow_pickle=False) as data:
            control = dict(data)
        by_foot.extend(events(control))
        for sign in ('plus','minus'):
            path = root/'results'/(base.replace('-zero-','-'+sign+'-')+'.npz')
            with np.load(path,allow_pickle=False) as z:
                trial = dict(z)
            pairs.append(impulse_pair(control,trial))
            by_foot.extend(events(trial))
    out.mkdir(parents=True,exist_ok=True)
    save(out,'first_response.csv',pairs)
    save(out,'measured_pressure.csv',by_foot)
    return pairs,by_foot


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    effects, feet = run(args.root,args.out)
    print(len(effects),'paired interventions',len(feet),'leg histories')
