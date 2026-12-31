"""Explain paired success reversals using the first measured Stand violation."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_acceptance_trials import reference
from .go2_robust_acceptance_independent import _stand


def conditions(r,ref):
    feet=r[:,44:56].reshape(-1,4,3)
    angles=np.deg2rad(r[:,4:7])
    inverse=Rotation.from_euler('xyz',angles).inv().as_matrix()
    relative=np.einsum('tij,tfj->tfi',inverse,feet-r[:,None,1:4])
    def norm(x):
        return np.linalg.norm(x,axis=-1)
    def peak(x):
        return abs(x).max(axis=1)
    return dict(min_load_N=(r[:,10:14].min(1),np.greater,5.),
                foot_z_mm=(1000*np.ptp(feet[:,:,2],axis=1),np.less,10.),
                tilt_rad=(peak(angles[:,:2]),np.less_equal,.06),
                speed_mps=(norm(r[:,14:17]),np.less,.02),
                omega_radps=(norm(r[:,17:20]),np.less,.08),
                joint_deg=(np.rad2deg(peak(r[:,20:32]-ref['joints'])),np.less_equal,3.),
                footprint_mm=(1000*norm(relative[:,:,:2]-ref['feet'][:,:2]).max(1),np.less_equal,10.),
                height_mm=(1000*abs(r[:,3]-ref['body'][2]),np.less_equal,10.),
                angle_deg=(np.rad2deg(peak(angles[:,:2]-ref['rpy'][:2])),np.less_equal,1.))


def diagnose(r,ref,t):
    gates=conditions(r,ref)
    valid=np.logical_and.reduce([op(x,b) for x,op,b in gates.values()])
    np.testing.assert_array_equal(valid,_stand(r,ref))
    np.testing.assert_array_equal(valid,r[:,9])
    return {key:float(x[t]) for key,(x,op,b) in gates.items() if not op(x[t],b)}


def analyze(folder):
    short=read(folder/'checks/short-response.json')
    report=read(folder/'checks'/short['report'])
    def source(name):
        return checked_path(folder,name,report['files'][folder.name+'/'+name])
    plan=read(source('plans/'+folder.name+'.json'))
    with np.load(source('src/home_gait/loaded_stand.npz'),allow_pickle=False) as z:
        stand=dict(z)
    out=[]
    for pair in short['rows']:
        if pair['on_pass']==pair['off_pass']:
            continue
        tick,reason=pair['on_failure'] if pair['off_pass'] else pair['off_failure']
        row=dict(pair=pair['noise'],key=pair['key'],head=pair['head'],won=pair['on_pass'],
                 tick=tick-pair['release'],reason=reason)
        for c in plan:
            if c['robust']['noise']!=pair['noise']:
                continue
            name='results/'+c['name']
            with np.load(source(name+'.credit.npz'),allow_pickle=False) as d:
                option=d['options'][int(d['experiment'][0])]
                label='on' if option[2] else 'off'
            with np.load(source(name+'.npz'),allow_pickle=False) as z:
                r=z['rows']
                phase=z['robust_phase']
                n=c['n']
                hold=np.flatnonzero(phase[n:]=='hold')
                misses=np.flatnonzero(~r[n+1:,9].astype(bool))
                row[label]=dict(gates=diagnose(r,reference(z,c,stand),tick),
                                phase=str(phase[min(tick-1,len(phase)-1)]),
                                hold=int(hold[0]) if len(hold) else None,
                                stable=int(misses[-1])+2 if len(misses) else 1)
                if len(r)!=n+221 or row[label]['stable']>220:
                    row[label]['stable']=None
        require('on' in row and 'off' in row,'missing matched output')
        out.append(row)
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs='+',type=Path)
    for folder in p.parse_args().folders:
        rows=analyze(folder)
        (folder/'checks/stand-deltas.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
        for row in rows:
            loss=row['off' if row['won'] else 'on']
            print(row['pair'],row['reason'],loss['phase'],loss['stable'],loss['gates'])
