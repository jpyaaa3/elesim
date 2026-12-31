"""Read-only brake yaw decomposition for frozen oldR and newR W/S traces.

CSV goes to stdout. Missing and aborted runs remain visible. The phases and
acceptance criteria are owned by go2_compound_regression, not this diagnostic.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_compound_registry import digest
from ..experiments.go2_lateral_validation import PARENT
from ..experiments.go2_precision_trials import check_trace
from ..experiments.go2_repair_home_landing import footprint_angle
from .go2_home_precision import anchors_and_travel
from .go2_repair_home import _motion, inspect


# The first delivery was intentionally incomplete. Reproduce that specific
# diagnostic without silently mixing in files arriving after the report.
INITIAL = {'W': (0,4,6,8,120,121,122,123,125,127,129,140,144,146,148), 'S': (0,1,2,3)}


def boundaries(yaw, phase, loads):
    """Measure only complete phase-aligned cycles at 100 Hz."""
    ticks = np.arange(2*((-phase)%24), len(yaw), 48)
    if len(ticks)<3:
        raise ValueError('Less than two full braking cycles')
    angles = yaw[ticks]
    delta = np.diff(angles)
    support = (loads[ticks[0]:ticks[1]]>1.).sum(1)
    # Any intervening boundary must lie within 0.25 degrees of both ends.
    # These are fixed-endpoint lower bounds, not alternative pass criteria.
    lower = abs(angles[2:]-angles[:-2])/2.
    result = dict(first_boundary_ms=10*ticks[0], peak_window=abs(delta).argmax()+1,
                  fixed_02_min_max_deg=lower[0], fixed_triple_min_max_deg=max(lower),
                  no_support_ms=10*(support==0).sum(), single_support_ms=10*(support==1).sum(),
                  supporters_b1=(loads[ticks[1]]>1.).sum(),
                  b0_rate_deg_s=100.*(yaw[ticks[0]]-yaw[ticks[0]-1]) if ticks[0] else None)
    for i,a in enumerate(angles):
        result[f'b{i}_deg'] = a
    for i,d in enumerate(delta,1):
        result[f'net{i}_deg'] = d
    return result


def sole_centers(q):
    """Leg-major FK, including the measured point 2 mm behind the foot link."""
    hip, thigh, calf = np.asarray(q).reshape(-1,4,3).transpose(2,0,1)
    side = np.array([1.,-1.,1.,-1.])
    shin = thigh+calf
    depth = .213*(np.cos(thigh)+np.cos(shin))-.002*np.sin(shin)
    x = .1934*np.array([1.,1.,-1.,-1.])-.213*(np.sin(thigh)+np.sin(shin))-.002*np.cos(shin)
    y = .0465*side+.0955*side*np.cos(hip)+depth*np.sin(hip)
    z = .0955*side*np.sin(hip)-depth*np.cos(hip)
    return np.stack((x,y,z),axis=-1)


def fixed_target_start(writes, stand):
    """Start of the final run of exact position commands. No claim of stability."""
    fixed = (writes[:,1]==1.) & np.all(writes[:,7:]==stand,axis=1)
    if not len(fixed) or not fixed[-1]:
        return None
    return int(len(fixed)-np.cumprod(fixed[::-1]).sum())


def placement(z, stop, yaw, writes):
    """Decompose the measured body turn after the last four-foot acquisition."""
    loads = stop[:,10:14]
    feet = stop[:,44:56].reshape(-1,4,3)
    xy = feet[:,:,:2]
    anchors, travel = anchors_and_travel(xy,loads)
    result = dict(travel_mm=np.linalg.norm(travel,axis=2).max(), end_deg=yaw[-1])
    if (loads[-1]<=1.).any():
        return result
    land = int(anchors[-1].max())
    ref_rot = Rotation.from_euler('xyz', [*z['r_ref_rpy'][:2], float(z['r_heading'])])
    ref = ref_rot.apply(z['r_ref_feet'])[:,:2]
    footprint = np.rad2deg(footprint_angle(ref,xy))
    change = yaw[-1]-yaw[land]
    gap = footprint[land]-yaw[land]
    result.update(last_land_ms=10*land, body_land_deg=yaw[land], foot_land_deg=footprint[land],
                  gap_land_deg=gap, body_after_land_deg=change,
                  foot_after_land_deg=footprint[-1]-footprint[land],
                  land_predict_error_deg=abs(footprint[land]-yaw[-1]),
                  same_direction=change*gap>0)
    fixed = fixed_target_start(writes,z['stand'])
    if fixed is not None:
        result.update(fixed_ms=10*fixed, body_fixed_deg=yaw[fixed],
                      foot_fixed_deg=footprint[fixed], gap_fixed_deg=footprint[fixed]-yaw[fixed],
                      after_fixed_deg=yaw[-1]-yaw[fixed])
        if fixed>=land:
            result.update(land_to_fixed_deg=yaw[fixed]-yaw[land],
                          foot_land_to_fixed_deg=footprint[fixed]-footprint[land])

    # Confirm the leg ordering and point convention against the physics trace
    # before using this FK to interpret position commands. No torque-to-pose fit.
    measured = sole_centers(stop[:,20:32].reshape(-1,3,4).transpose(0,2,1))
    rot = Rotation.from_euler('xyz',stop[:,4:7],degrees=True).as_matrix()
    reconstructed = measured@rot.transpose(0,2,1)+stop[:,None,1:4]
    result['fk_error_mm'] = 1000.*abs(reconstructed-feet).max()
    if not result['fk_error_mm']<=.01:
        raise ValueError('Reconstructed feet differ from recorded centers')
    if land<len(writes) and writes[land,1]==1.:
        project = ref_rot.as_matrix()[:2,:].T
        ref_goal = sole_centers(z['stand'])@project
        target = sole_centers(writes[land,7:])@project
        result['target_twist_land_deg'] = np.rad2deg(footprint_angle(ref_goal,target)[0])
    return result


def analyze(path, case, plan_hash):
    check_trace(path,case,plan_hash,PARENT)
    score = inspect(path)
    if not score['completed']:
        return dict(status='aborted',fault=score['fault'],brake_pass=False)
    result = {k:score.get(k) for k in ('nearest','slip_mm','cycle_net_deg','cycle_mean_deg',
                                       'hold_yaw_deg','distance_pass','stand_s','brake_pass')}
    with np.load(path,allow_pickle=False) as z:
        n = case['n']
        rows = z['rows']
        stop = rows[n:]
        _, yaw = _motion(rows,float(z['r_heading']))
        yaw = yaw[n:]
        result.update(status='complete', release_deg=yaw[0],
                      **boundaries(yaw,case['phase'],stop[:,10:14]),
                      **placement(z,stop,yaw,z['write'][n:]))
    np.testing.assert_allclose(abs(result[f"net{result['peak_window']}_deg"]),
                               result['cycle_net_deg'],rtol=0,atol=1.e-7)
    np.testing.assert_allclose(result['travel_mm'],result['slip_mm'],rtol=0,atol=1.e-6)
    return result


def records(root,initial=False):
    freeze = json.loads((root/'sealed/freeze.json').read_text())
    if freeze['id']!=PARENT:
        raise ValueError('Unexpected freeze')
    for lane in ('oldR','newR'):
        plan = f'sealed/{lane}.json'
        checksum = freeze['files'][plan]
        if digest(root/plan)!=checksum:
            raise ValueError('Changed source plan '+plan)
        for c in json.loads((root/plan).read_text()):
            if c['path']!='RFixed' or c['key'] not in INITIAL:
                continue
            if initial and lane=='oldR' and int(c['name'].split('-')[-1]) not in INITIAL[c['key']]:
                continue
            path = root/'results'/(c['name']+'.npz')
            result = analyze(path,c,checksum) if path.is_file() else dict(status='missing')
            yield dict(name=c['name'],lane=lane,key=c['key'],group=c['r_group'],**result)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--initial',action='store_true',help='First 19 archived and two novel W/S cases')
    args = parser.parse_args()
    rows = list(records(args.root,args.initial))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                            lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
