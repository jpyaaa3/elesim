"""Certify impossible single-diagonal stops and find four-foot endpoint IK witnesses."""
import argparse
import csv
import itertools
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

LEGS = ('FL', 'FR', 'RL', 'RR')
DIAGONALS = ((0, 3), (1, 2))
DISTANCE_TOL = .05
STANCE_TOL = .01


def load_leg(root, name):
    joints = [root.find(f"joint[@name='{name}_{part}_joint']") for part in ('hip', 'thigh', 'calf', 'foot')]
    xyz = [np.fromstring(j.find('origin').get('xyz'), sep=' ') for j in joints]
    coll = root.find(f"link[@name='{name}_foot']/collision")
    center = np.fromstring(coll.find('origin').get('xyz'), sep=' ')
    for joint in joints:
        assert np.allclose(np.fromstring(joint.find('origin').get('rpy'), sep=' '), 0.)
    for joint, axis in zip(joints, np.eye(3)[[0, 1, 1]]):
        np.testing.assert_allclose(np.fromstring(joint.find('axis').get('xyz'), sep=' '), axis)
    assert xyz[0][2] == 0 and not np.any(xyz[1][[0, 2]]) and not np.any(xyz[2][:2]) and not np.any(xyz[3][:2])
    assert center[1] == 0
    limits = np.array([[float(j.find('limit').get(k)) for k in ('lower', 'upper')] for j in joints[:3]])
    a = -xyz[2][2]
    b = math.hypot(center[0], xyz[3][2]+center[2])
    beta = math.atan2(-center[0], -xyz[3][2]-center[2])
    # Maximize the hip-to-foot distance over the calf interval. The hip's
    # lateral link is orthogonal to both sagittal links under any abduction.
    lower, upper = limits[2]+beta
    assert -math.pi < lower < upper < 0
    reach = np.linalg.norm(xyz[0])+math.sqrt(xyz[1][1]**2+a*a+b*b+2*a*b*math.cos(upper))
    return xyz[0], xyz[1][1], a, b, beta, limits, float(coll.find('geometry/sphere').get('radius')), reach


def pose_grid():
    # Samples for a constructive endpoint search, never used to prove infeasibility.
    axes=([0.,-.025,-.05,.025,.05],[0.,-.025,.025,-.05,.05],
          np.arange(.34,.159,-.02),np.deg2rad([0,-15,15,-30,30,-45,45]),
          np.deg2rad([0,-15,15,-30,30,-45,45]))
    return [a.ravel() for a in np.meshgrid(*axes,indexing='ij')]


def terminal_pose(legs,xy,fixed,target,start_side,grid):
    delta,side,height,roll,pitch=grid
    sr,cr,sp,cp=np.sin(roll),np.cos(roll),np.sin(pitch),np.cos(pitch)
    distance=target+delta
    valid=(np.abs(start_side+side)<=.10)&(cr*cp>.5)
    joints=[None]*4
    for i in [*fixed,*(i for i in range(4) if i not in fixed)]:
        base,offset,a,b,beta,bounds,radius,_=legs[i]
        # The requested heading is the world X axis. Apply the inverse trunk
        # rotation to the chosen world foot center before solving each leg.
        points=[(xy[i,0]+distance,xy[i,1]-side)] if i in fixed else (
            (base[0]+dx,base[1]+offset+dy) for dx,dy in itertools.product(
                [0.,-.06,.06,-.12,.12,-.18,.18], [0.,-.04,.04]))
        found=np.zeros_like(valid)
        chosen=np.zeros((3,len(valid)))
        for point in points:
            wx,wy=point
            wz=radius-height
            x=cp*wx-sp*wz-base[0]
            intermediate=sp*wx+cp*wz
            y=cr*wy+sr*intermediate-base[1]
            z=-sr*wy+cr*intermediate
            square=y*y+z*z-offset*offset
            depth=np.sqrt(np.maximum(0.,square))
            hip=np.arctan2(y,-z)-np.arctan2(offset,depth)
            cosine=(x*x+depth*depth-a*a-b*b)/(2*a*b)
            bend=-np.arccos(np.clip(cosine,-1,1))
            thigh=np.arctan2(-x,depth)-np.arctan2(b*np.sin(bend),a+b*np.cos(bend))
            q=np.array([hip,thigh,bend-beta])
            possible = (square>0)&(abs(cosine)<=1)&((q>=bounds[:,0,None])&(q<=bounds[:,1,None])).all(0)
            if i<2:
                knee=height-sp*(base[0]-a*np.sin(thigh))+cp*(
                    sr*base[1]+offset*np.sin(roll+hip)-a*np.cos(thigh)*np.cos(roll+hip))
                possible &= knee>=.15
            take=valid & possible & ~found
            chosen[:,take]=q[:,take]
            found |= possible
            if np.all(found[valid]):
                break
        valid &= found
        joints[i]=chosen
        if not valid.any():
            return None
    idx=np.flatnonzero(valid)[0]
    return dict(witness_distance_m=distance[idx],witness_side_shift_m=side[idx],
                witness_base_height_m=height[idx],witness_roll_rad=roll[idx],witness_pitch_rad=pitch[idx],
                witness_fixed='+'.join(LEGS[i] for i in fixed),
                witness_joints_rad=' '.join(f'{angle:.10f}' for angle in np.vstack(joints)[:,idx]))


def evaluate(legs, xy, load, target, start_side, grid):
    contact = load > 1
    pairs = [p for p in DIAGONALS if contact[list(p)].all()]
    reach = np.array([leg[-1] for leg in legs])
    # Smallest possible forward projection required of each fixed leg, allowing
    # both the body and foot their most favorable independent tolerances.
    excess = xy[:, 0]+target-DISTANCE_TOL-STANCE_TOL-reach
    def score(pair):
        return max(excess[list(pair)])
    any_pairs = [p for p in itertools.combinations(range(4), 2) if contact[list(p)].all()]
    unrestricted = min(map(score, any_pairs), default=None)
    best = min(pairs, key=score) if pairs else None
    margin = score(best) if best else None
    row = dict(target_m=target, loaded=' '.join(np.array(LEGS)[contact]),
               best_fixed='' if not best else '+'.join(LEGS[i] for i in best),
               limiting_leg='' if not best else LEGS[max(best,key=lambda i:excess[i])],
               excess_m=margin, any_two_excess_m=unrestricted)
    row.update(status='no_loaded_diagonal' if not best else 'outside_reach' if margin>1e-8 else 'undetermined',
               witness_distance_m=None, witness_side_shift_m=None, witness_base_height_m=None,
               witness_roll_rad=None,witness_pitch_rad=None,witness_fixed=None, witness_joints_rad=None)
    if row['status'] != 'undetermined':
        return row
    for fixed in pairs:
        witness=terminal_pose(legs,xy,fixed,target,start_side,grid)
        if witness:
            row.update(status='endpoint_ik',**witness)
            break
    return row


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','urdf','out'):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    legs=[load_leg(ET.parse(args.urdf).getroot(), name) for name in LEGS]
    grid=pose_grid()
    rows=[]
    for bank in range(3):
        with np.load(args.folder/f'ramp-{bank}.npz') as data:
            body,feet,loads=(data[k][0] for k in ('body','feet','loads'))
            for i,h in enumerate(data['heading']):
                axis=np.array([np.cos(h),np.sin(h)],dtype=float)
                across=np.array([-axis[1],axis[0]])
                xy=(feet[i,:,:2]-body[i,:2])@np.column_stack([axis,across])
                target=.48*data['speed'][i]
                row=evaluate(legs,xy,loads[i],target,(body[i,:2]-data['origin'][i])@across,grid)
                rows.append(dict(source=data['source'][i],idle=data['idle'][i],phase=data['command_phase'][i],**row))
    assert len(set((r['source'],r['idle'],r['phase']) for r in rows))==len(rows)==288
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'conditions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('reach_m',legs[0][-1],Counter(r['status'] for r in rows))
    print('free-pair reach failures',sum(r['any_two_excess_m'] is not None and r['any_two_excess_m']>1e-8 for r in rows))
    print(max((r for r in rows if r['excess_m'] is not None), key=lambda r:r['excess_m']))


if __name__=='__main__':
    main()
