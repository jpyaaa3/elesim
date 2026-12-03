"""Project recorded training-entry PD targets into one shared mirrored half-cycle."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def drive_basis(half,loads):
    """Fixed sagittal force basis from training contact fractions and the leg Jacobian."""
    # Use the substep immediately before each command, matching the live controller.
    weight=loads/np.maximum(loads.sum(axis=-1,keepdims=True),1.)
    mirrored=weight[:,12:][:,:,:,[1,0,3,2]]
    share=(.5*(weight[:,:12]+mirrored)).mean(axis=(0,2))
    q=np.asarray(half).reshape(12,4,3)
    thigh=q[:,:,1]
    shank=thigh+q[:,:,2]
    basis=np.zeros_like(q)
    basis[:,:,1]=.213*(np.cos(thigh)+np.cos(shank))*share/50.
    basis[:,:,2]=.213*np.cos(shank)*share/50.
    return basis.reshape(12,12)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('baseline','recording','urdf','output'):
        cli.add_argument(arg,type=Path)
    cli.add_argument('--add-drive-basis',type=Path,metavar='MOTION',help='Attach a fixed force basis to an existing final table')
    args=cli.parse_args()
    cfg=json.loads(args.baseline.read_text())
    if args.add_drive_basis:
        with np.load(args.recording) as record,np.load(args.add_drive_basis) as motion:
            end=int(min(record['stop_tick'])//24)*24
            loads=motion['foot_loads_n'][2*48-1:2*end-1:2].reshape(-1,24,4,4)
        cfg['final_drive_rad_per_n']=drive_basis(cfg['final_half_rad'],loads).tolist()
        args.output.write_text(json.dumps(cfg,indent=2)+'\n')
        return
    with np.load(args.recording) as trace:
        end=int(min(trace['stop_tick'])//24)*24
        cycles=trace['motor_rad'][48:end][:,:,trace['leg_order']].reshape(-1,24,4,4,3)
    sign=np.array([-1,1,1])
    half=.5*(cycles[:,:12]+cycles[:,12:][:,:,:,[1,0,3,2]]*sign)
    joints={j.get('name'):j for j in ET.parse(args.urdf).findall('joint')}
    bounds=np.array([[[float(joints[f'{leg}_{joint}_joint'].find('limit').get(a))
                       for joint in ('hip','thigh','calf')] for leg in ('FL','FR','RL','RR')]
                     for a in ('lower','upper')])
    reflected=bounds[:,[1,0,3,2]]*sign
    lo=np.maximum(bounds[0],reflected.min(0)).ravel()
    hi=np.minimum(bounds[1],reflected.max(0)).ravel()
    cfg.update(final_half_rad=np.clip(half.mean(axis=(0,2)).reshape(12,12),lo,hi).tolist(),
               final_joint_limits=[lo.tolist(),hi.tolist()])
    args.output.write_text(json.dumps(cfg,indent=2)+'\n')


if __name__=='__main__':
    main()
