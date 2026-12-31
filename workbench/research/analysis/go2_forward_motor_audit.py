"""Audit a 30-cycle forward replay against recorded angles, contacts and motor commands."""
import argparse
import csv
from pathlib import Path

import numpy as np


def audit(folder):
    with (folder/'scores.csv').open() as f:
        rows=list(csv.DictReader(f))
    with np.load(folder/'motion.npz') as motion, np.load(folder/'final-goals.npz') as log:
        state=motion['state']
        w,x,y,z=state[:721,:,3:7].transpose(2,0,1)
        yaw=np.rad2deg(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)),axis=0))
        net=np.diff(yaw[::24],axis=0)
        average=np.abs((yaw[1:]-np.rad2deg(motion['heading'])).reshape(30,24,-1).mean(1)).max(0)
        pair=motion['foot_loads_n'][48:192]
        paired=2*(np.minimum(pair[:,:,0],pair[:,:,3])+np.minimum(pair[:,:,1],pair[:,:,2]))/np.maximum(pair.sum(2),1)
        floor=motion['knee_center_floor_m'][:1441]
        sole=motion['knee_sole_m'][:1441]
        knee=np.minimum(floor,sole).min((0,2))
        swing=((floor[1:]-sole[1:]).reshape(30,48,len(rows),2).max(1).min(-1)>.01).mean(0)
        hits=(motion['nonfoot_force_n'][:1440]>1).sum(0)
        motor=log['motor_rad'].reshape(-1,len(rows),3,4)
        begin=int(log['cruise_tick'])
        result=[]
        for lane,row in enumerate(rows):
            end=int(log['stop_tick'][lane])
            old=motor[begin-12:end-12,lane][:,:,[1,0,3,2]].copy()
            old[:,0]*=-1
            difference=np.abs(motor[begin:end,lane]-old)
            heading=motion['heading'][lane]
            axis=np.array([np.cos(heading),np.sin(heading)])
            xy=state[:end+1,lane,:2]-state[0,lane,:2]
            cruise=(xy[end]-xy[48])@axis/((end-48)*.02)
            path=np.abs(xy@[-axis[1],axis[0]]).max()
            step=np.abs(net[:,lane]).max()
            drift=np.abs(np.cumsum(net[:,lane])).max()
            np.testing.assert_allclose([cruise,path,step,average[lane],drift,paired[:,lane].mean()],
                    [float(row[k]) for k in ('cruise_m_s','walk_path_m','path28_step','path28_center',
                                             'path28_drift','cycles_2_4_paired_load')],atol=5.e-5,rtol=1.e-5)
            if int(row['path28_cycles'])==30:
                np.testing.assert_allclose([knee[lane],swing[lane],hits[lane]],
                    [float(row[key]) for key in ('path28_knee','path28_swing','path28_hits')],atol=1e-6)
            walk=(int(row['path28_cycles'])==30 and cruise>=.8 and path<=.1 and step<=.25
                  and drift<=1 and average[lane]<=.5 and float(row['path28_knee'])>=.15
                  and float(row['path28_swing'])>=.4 and int(row['path28_hits'])==0)
            result.append(dict(source=row['source'],idle_tick=row['idle_tick'],
                idle_offset_seconds=float(row.get('idle_offset_seconds',0)),cycles=row['path28_cycles'],
                cruise_m_s=cruise,distance_30_m=xy[720]@axis,entry_m=xy[48]@axis,path_cm=100*path,
                worst_cycle_net_deg=step,max_boundary_drift_deg=drift,max_cycle_mean_deg=average[lane],
                knee_cm=100*float(row['path28_knee']),swing_fraction=row['path28_swing'],nonfoot=row['path28_hits'],
                paired_load_pct=100*paired[:,lane].mean(),bob_cm=100*float(row['mean_cycle_bob_m']),
                final_mirror_ticks=len(old),exact_ticks=int((difference==0).all((1,2)).sum()),
                max_motor_error_rad=difference.max(),walk_pass=walk,
                stop_hold_s=row['hold_s'],stop_distance_cm=100*float(row['stop_distance_m']) if row['stop_distance_m'] else '',
                stop_slip_cm=100*float(row['slip_m']),stop_pass=row['passed']))
    stop_file=folder/'stop.npz'
    if stop_file.exists():
        with np.load(stop_file) as data:
            bodies=data['body']
            loads=data['loads']
            for lane,row in enumerate(result):
                if not row['stop_hold_s']:
                    continue
                start=round(float(row['stop_hold_s'])*100)
                span=slice(start,start+101)
                held=bodies[span,lane]
                assert len(held)==101 and (loads[span,lane]>1).all()
                assert np.linalg.norm(held[:,7:9],axis=1).max()<=.03
                assert np.linalg.norm(held[:,:2]-held[:1,:2],axis=1).max()<=.01
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('directories',type=Path,nargs='+')
    cli.add_argument('--labels',nargs='+')
    args=cli.parse_args()
    labels=args.labels or [d.name for d in args.directories]
    if len(labels)!=len(args.directories):
        cli.error('Expected one label per recorded rollout')
    rows=[dict(policy=label,**row) for d,label in zip(args.directories,labels) for row in audit(d)]
    with args.out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)
