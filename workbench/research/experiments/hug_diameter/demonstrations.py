"""Probe a small family of possible demonstrations, restricted to training vertices.

These paths may provide offline training data. None of the commands from this file
are issued in a PPO episode or used to qualify an actor or a held-out point.
"""
from pathlib import Path
import argparse
import json
import numpy as np

from .blend import validate
from .reuse import digest, write_batch
from .library import read
from . import geometry


def reference(root, key):
    m = read(root/'manifest.json')
    for stage in ('reverse','check','ppo-plan'):
        r = m['stages'][key+'/'+stage]
        if r['status']!='complete' or not r['result']['accepted']:
            raise ValueError('Incomplete teacher')
    r = m['stages'][key+'/ppo-plan']
    path = root.parent / Path(r['output']).relative_to('/out/plans') / 'plan/reference-path.npz'
    if digest(path)!=r['artifacts']['plan/reference-path.npz']:
        raise ValueError('Teacher checksum mismatch')
    with np.load(path,allow_pickle=False) as z:
        commands = z['command'].copy()
    return commands, digest(path)


def approach(reference, ticks):
    """Use the entire measured GA motion, removing only its final stationary plateau."""
    k = np.flatnonzero((abs(reference-reference[-1])>1e-9).any(1))[-1]+1
    return np.stack([np.interp(np.linspace(k,0,ticks+1),np.arange(len(reference)),a)
                     for a in reference.T],axis=1)


def teaching_motion(ga, q3, q4, duration, preload, *, approach_steps=68):
    first = approach(ga, approach_steps)
    # Move both bends toward the tight locus while lifting. Physical feasibility
    # and absence of side collisions are measured, never assumed from this hint.
    lift = np.repeat(first[-1:],duration+preload+1,axis=0)
    lift[preload:,1] = np.linspace(first[-1,1],0,duration+1)
    n = max(preload,9)
    lift[:,2:] = np.linspace(first[-1,2:],np.deg2rad([q3,q4])/5,n+1)[np.minimum(np.arange(len(lift)),n)]
    segments = np.concatenate((first[:-1],lift))
    ticks = np.arange(2001)/10
    return validate(np.stack([np.interp(ticks,np.arange(len(a)),a) for a in segments.T],axis=1))


def build(root, output, teacher=None, slot=None):
    s=read(root/'selection.json')
    cmds,rows=[],[]
    if teacher is not None and slot is None:
        raise ValueError('Choose a single vertex for an alternate teacher')
    for i,case in enumerate(s['cases'][:3]):
        if slot is not None and i != slot:
            continue
        if teacher is None:
            ga,sha = reference(root,case['case_id'])
        else:
            from ..hug_pipeline.contracts import load_study
            from .reselect import load
            plan,path=load(teacher,load_study(root),case)
            ga,sha=path['command'],plan['reference_path_sha256']
        if case['diameter_mm']!=150 or not np.allclose(ga[0],case['goal_command']) or not np.allclose(ga[-1],case['home_command']):
            raise ValueError('Inconsistent D150 teacher')
        for j,q3 in enumerate([case['q_deg'][0], -71., -59.]):
            for q4 in [-151.,-155.,-159.]:
                for duration in [20,28]:
                    for preload in [0,4,9]:
                        try:
                            commands = teaching_motion(ga,q3,q4,duration,preload)
                        except ValueError as e:
                            if 'slew' not in str(e):
                                raise
                            continue
                        rows.append(dict(case_id=case['case_id'],point=i+1,rank=0,q_deg=case['q_deg'],
                                         xy_mm=case['xy_mm'],method='ga_demo',split='train',
                                         initial_pose_sha256=sha,finish_q=[q3,q4],duration=duration,
                                         q3_strategy=j,preload=preload,lane=len(cmds)))
                        cmds.append(commands)
    print('D150 teacher lanes',len(rows))
    write_batch(output,'demo150',150.,rows,cmds,activation='for initialisation only')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--teacher',type=Path)
    p.add_argument('--slot',type=int,choices=(0,1,2))
    args=p.parse_args()
    build(args.study,args.output,args.teacher,args.slot)
