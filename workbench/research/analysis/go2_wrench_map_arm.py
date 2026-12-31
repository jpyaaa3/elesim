"""Offline fixed-base upper assembly inverse dynamics for public arm paths.

10 ms in SI, q3 and q4 are per-node. Reaction on the body at the base
origin in +X forward, +Y left, +Z up. No stance, terrain, free-base motion,
collision response or servo tracking is simulated by this calculation.
"""
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
import json

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments import go2_gen2_payload as payload
from ..experiments.go2_gen2_grip_sweep import SPEED, ACCEL
from ..experiments.go2_gen2_linear_load import rail_path
from ..experiments.go2_gen2_surface_rail import rail_path as d100_rail_path, validate_rail
from ..support.go2_gen2_arm_range import segments
from ..support.go2_gen2_second_screen import sweep


DT = .01
EVIDENCE = Path(__file__).resolve().parents[2] / 'evidence'
ARCHIVE = EVIDENCE/'generated/go2-gen2-1222g1/inc235/bound320'
COMPACT = EVIDENCE/'curated/planning/go2_wrench_arm_paths.json'
COMPACT_PIN = '169010c3a45d33779652b634ff3670a9c7f9a590e47bbe2ec5560129c6e5fb7c'
PINS = {
    'wide': ('curated/planning/go2_wrench_arm_rails.json', '99e96f8a58d401827d517b06c31db35c57980d86cd77f278866d673c3b26c7a8'),
    'range': ('v2-range466/geometry.json', 'ecd7d0a16308f08ef815e00cd03084c61ba6bcad998769cd4aa5adc2b5a665d2'),
    'grip': ('v2-input975/226101-grip.json', '50088820ca78bac4dad438ff2851ee8939b8f906717beb1d70b6716c0ecc479d'),
    'wrap': ('v2-input975/226101-wrap.json', '1eed7a3551925846f5edf26896301afb2fabea4479b5a27c3247453e426eb9d5'),
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _path(q, probe, label, index, parent, certificate=None):
    path, pin = PINS[label]
    digest = sha256(q.astype('<f8').tobytes()).hexdigest()
    _require(digest == probe['target_sha256'] and min(probe['body_floor_min_mm']) > 20.
             and all(probe[key]['accepted'] for key in ('pilot_tickwise','sim_samples','legacy_segment')),
             'unapproved geometry or different tickwise commands')
    return dict(group_id=f'{label}-{index}', source=path, parent=parent,
                source_sha256=pin, path_sha256=digest, q=q, dt=DT), certificate


def _compact_records(label):
    """Reconstruct pinned paths without the old generated trees or any weights."""
    raw = COMPACT.read_bytes()
    _require(sha256(raw).hexdigest()==COMPACT_PIN, 'changed compact geometry')
    rows = json.loads(raw)[label]
    if label == 'range':
        return dict(segments=rows)
    for row in rows:
        probe = row['gen2_probe']
        if label == 'grip':
            q = sweep(probe['half_ticks'],*row['stroke'])
        else:
            plant = row['gen2_carry']
            cert = plant['certificate']
            rail = cert['rail']
            whole = d100_rail_path(plant['static_pose'],rail['span_mm'],rail['half_ticks'],
                                   release=row['n'])
            for key in ('contact_errors_mm','clearance_margin_mm'):
                cert[key] = [cert[key]]*len(whole)
            q = whole[181:182+2*rail['half_ticks']]
        probe['q'] = q.tolist()
    return rows


def paths():
    """Use public development data only. Keep every mass on a path together."""
    for label, (filename, pin) in PINS.items():
        source = EVIDENCE/filename if label == 'wide' else ARCHIVE/filename
        if label != 'wide' and not source.exists():
            records = _compact_records(label)
        else:
            raw = source.read_bytes()
            _require(sha256(raw).hexdigest()==pin, 'wrong archived file')
            records = json.loads(raw)
        if label == 'range':
            for i, (row, (q, _)) in enumerate(zip(records['segments'],segments(), strict=True)):
                _require(row['passed'], 'unapproved arm segment')
                pair = np.vstack((q, q[-2::-1]))
                yield _path(pair,row['geometry'],label,i,f'range466-segment-{i}')
        elif label == 'wide':
            for i, row in enumerate(records):
                cert = row['certificate']
                rail = cert['rail']
                whole = rail_path(row['pose'],rail['span_mm'],rail['half_ticks'])
                _require(len(whole)==cert['path_samples'] and sha256(whole.tobytes()).hexdigest()==cert['path_sha256'],
                         'unmatched cylinder rail')
                for key in ('contact_errors_mm','clearance_margin_mm'):
                    cert[key] = [cert[key]]*len(whole)
                q = whole[181:182+2*rail['half_ticks']]
                yield _path(q,rail['checks'],label,i,f"center-{cert['anchor_index']}",cert)
        else:
            for i, row in enumerate(records):
                _require(row['split']=='train', 'development data required')
                probe = row['gen2_probe']
                q = np.array(probe['q'])
                cert = None
                if label == 'wrap':
                    validate_rail(row,q)
                    cert = row['gen2_carry']['certificate']
                yield _path(q,probe,label,i,row['name'],cert)


def rates(q):
    """Finite differences at the sampled targets, held before and after."""
    _require(q.shape==(len(q),4) and np.isfinite(q).all(), 'invalid path')
    pad = np.pad(q, ((1,1),(0,0)), mode='edge')
    speed = np.diff(pad,axis=0)/DT
    accel = np.diff(speed,axis=0)/DT
    fraction = abs(speed).max(0)/SPEED
    peak = abs(accel).max(0)/ACCEL
    _require(max(max(fraction),max(peak)) <= 1.+1.e-9,'servo envelope')
    return (speed[1:]+speed[:-1])*.5, accel, fraction, peak


def _mv(matrix, vec):
    return (matrix@np.asarray(vec)[...,None])[...,0]


def _poses(xml, q, speedup=1.):
    """Recursive link motion in base coordinates, returned in tree order."""
    root = ET.fromstring(xml)
    joints = {j.find('child').get('link'): j for j in root.findall('joint')}
    links = {link.get('name'): link for link in root.findall('link')}
    dq, ddq, speed, accel = rates(q)
    _require(speedup >= 1. and max(max(speed)*speedup, max(accel)*speedup**2)<=1.+1.e-9,
             'retimed servo envelope')
    dq *= speedup
    ddq *= speedup**2
    state = {}
    zero = np.zeros((len(q),3))
    identity = np.broadcast_to(np.eye(3),(len(q),3,3))
    state['base'] = (zero,identity,zero,zero,zero)
    dof = {'housing':0, 'wedge':1, **{f'node{i}':2+i//5 for i in range(10)}}
    pending = ['plate']
    while pending:
        name = pending.pop()
        joint = joints[name]
        parent = joint.find('parent').get('link')
        pos, rot, w, alpha, a = state[parent]
        local, shift = payload._pose(joint)
        orient = rot@local
        delta = _mv(rot,shift)
        axis = None
        cap = None
        kind = joint.get('type')
        if kind!='fixed':
            _require(kind in ('revolute','prismatic'), 'unknown joint')
            axis = _mv(orient,payload._xyz(joint.find('axis'),'xyz'))
            d = dof.get(name)
            if d is None:
                _require(name.startswith('gripper_claw_'),'unmapped joint')
                val = v = acc = zero[:,:1]
            else:
                val, v, acc = [arr[:,d:d+1] for arr in (q,dq,ddq)]
            limits = joint.find('limit')
            cap = float(limits.get('effort'))
            _require(val.min()>=float(limits.get('lower')) and val.max()<=float(limits.get('upper'))
                     and np.max(abs(v))<=float(limits.get('velocity')), 'URDF range')
            if kind=='prismatic':
                delta = delta+axis*val
            else:
                orient = Rotation.from_rotvec(axis*val).as_matrix()@orient
        child_a = a+np.cross(alpha,delta)+np.cross(w,np.cross(w,delta))
        child_w, child_alpha = w,alpha
        if kind=='prismatic':
            child_a += axis*acc+2.*np.cross(w,axis*v)
        elif kind=='revolute':
            child_w = w+axis*v
            child_alpha = alpha+axis*acc+np.cross(w,axis*v)
        state[name] = (pos+delta,orient,child_w,child_alpha,child_a)
        yield name,parent,state[name],kind,axis,cap,payload._read(links[name].find('inertial'))
        pending.extend(child for child,j in joints.items() if j.find('parent').get('link')==name)


def solve(xml, q, speedup=1.):
    """Net force, torque, gravity-only wrench, signed effort / URDF limit."""
    links = list(_poses(xml,q,speedup))
    wrench, static = np.zeros((2,len(q),6))
    subtree = {name: np.zeros_like(wrench) for name,*_ in links}
    efforts = []
    for name,parent,(origin,rot,w,alpha,a),kind,axis,cap,body in reversed(links):
        shift = _mv(rot,body.center)
        center = origin+shift
        inertia = rot@body.inertia@rot.swapaxes(1,2)
        gravity = np.array([0.,0.,-9.81*body.mass])
        force = gravity-body.mass*(a+np.cross(alpha,shift)+np.cross(w,np.cross(w,shift)))
        moment = np.cross(center,force)-_mv(inertia,alpha)-np.cross(w,_mv(inertia,w))
        static[:,:3] += gravity
        static[:,3:] += np.cross(center,gravity)
        combined = subtree[name]
        combined[:,:3] += force
        combined[:,3:] += moment
        if axis is not None:
            component = combined[:,:3] if kind=='prismatic' else combined[:,3:]-np.cross(origin,combined[:,:3])
            efforts.append(-(component*axis).sum(1)/cap)
        if parent=='base':
            wrench += combined
        else:
            subtree[parent] += combined
    return wrench,static,np.column_stack(efforts)


def timing(q,cert):
    """Fixed path and phase grid, shortest uniform duration under planner caps."""
    h = len(q)//2
    duration = h*DT
    span = np.ptp(q,axis=0)
    _,_,speed,accel = rates(q)
    rail = cert['rail'] if cert else {}
    if rail.get('profile')=='s_curve':
        _require(not span[1:].any(), 'S-curve requires rigid rail travel')
        peak_speed = np.array([rail['speed_fraction'],0.,0.,0.])
        peak_accel = np.array([rail['peak_accel']/ACCEL[0],0.,0.,0.])
    else:
        # Rest-to-rest quintic with zero endpoint acceleration.
        peak_speed = 1.875*span/duration/SPEED
        peak_accel = 10./np.sqrt(3.)*span/duration**2/ACCEL
    speed = np.maximum(speed,peak_speed)
    accel = np.maximum(accel,peak_accel)
    limiting = max(speed.max(),np.sqrt(accel.max()))
    _require(0.<limiting<=1.+1.e-9, 'continuous servo envelope')
    factor = max(1.,1./limiting)
    return float(factor),speed*factor,accel*factor**2


def sample_arms(*, fast=False):
    """Affine mass dependence is exact for a prescribed motion at fixed geometry.

    fast=True is a continuous-time sensitivity study. It reuses the same
    certified path coordinates with a smaller sample interval, not a 100 Hz
    execution certificate or a servo tracking claim.
    """
    empty, reference = payload.compose_urdf('0',0.)
    grip, _ = payload.compose_urdf('G',1.)
    for entry,cert in paths():
        q = entry['q']
        speedup = 1.
        if fast:
            speedup,fraction,peak = timing(q,cert)
            entry = dict(entry,dt=DT/speedup)
        else:
            _,_,fraction,peak = rates(q)
        base = solve(empty,q,speedup)
        for mode in (('0','G','H') if cert else ('0','G')):
            if mode=='H':
                heavy,_ = payload.compose_urdf('H',3.,approval=cert,path_sha256=cert['path_sha256'])
            else:
                heavy = grip
            full = solve(heavy,q,speedup) if mode!='0' else base
            for j in (range(1,9) if mode!='0' else [0]):
                wrench, static, effort = [a+(j/8)*(b-a) for a,b in zip(base,full,strict=True)]
                ratio = float(abs(effort).max())
                _require(np.isfinite(wrench).all() and np.isfinite(ratio), 'nonfinite dynamics')
                yield dict(entry, mode=mode, mass_kg=(3 if mode=='H' else 1)*j/8, wrench=wrench, static=static,
                           peak_speed_fraction=fraction.tolist(), peak_accel_fraction=peak.tolist(),
                           peak_effort_ratio=ratio, diameter_mm=cert['diameter_mm'] if mode=='H' else None,
                           model_sha256=reference['source_sha256'], speedup=speedup)
