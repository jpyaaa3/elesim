"""Check the common walking prefix and summarize physically measured Stand returns."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from go2_stand_return import cycle_heading


def rows(path):
    with path.open() as fp:return list(csv.DictReader(fp))


def same_walk(before,after):
    with np.load(before) as a,np.load(after) as b:
        np.testing.assert_array_equal(a['stop_ticks'],b['stop_ticks'])
        # A backward case group can request the brake at different phases.
        for field,rate,extra in [('state',1,1),('foot_loads_n',2,0)]:
            left,right=a[field],b[field]
            for lane,end in enumerate(a['stop_ticks']):
                np.testing.assert_array_equal(left[:rate*end+extra,lane],right[:rate*end+extra,lane])


def same_motor_targets(before,after):
    with np.load(before) as a,np.load(after) as b:
        np.testing.assert_array_equal(a['stop_tick'],b['stop_tick'])
        left,right=a['motor_rad'],b['motor_rad']
        for lane,end in enumerate(a['stop_tick']):
            np.testing.assert_array_equal(left[:end,lane],right[:end,lane])


def original_heading(paths,rows):
    index=0
    for path in paths:
        with np.load(path) as a:
            body=a['body']
            angles=Rotation.from_quat(body[:,:,[4,5,6,3]].reshape(-1,4)).as_euler('xyz')[:,2].reshape(body.shape[:2])
            for lane,phase in enumerate(a['command_phase']):
                row=rows[index];index+=1
                if (int(row['source']),int(row['idle_tick']),int(row['phase']))!=(a['source'][lane],a['idle'][lane],phase):
                    raise ValueError('Original heading row does not match its physical trace')
                _,row['stand_cycle_net_deg'],row['stand_cycle_mean_deg']=cycle_heading(angles[:,lane],a['heading'][lane],phase)
    if index!=len(rows):raise ValueError('Incomplete original heading traces')


def summarize(group,policy,data):
    def val(k):return np.array([float(r[k]) if r.get(k) else np.nan for r in data])
    hold=val('hold_s');stand=val('stand_s')
    return dict(group=group,controller=policy,conditions=len(data),
                distance=int(((abs(val('error_m'))<=.05)&(abs(val('stop_error_m'))<=.05)).sum()),
                four_feet_1s=np.isfinite(hold).sum(),stand_1s=np.isfinite(stand).sum(),
                slip_1cm=(val('slip_m')<=.01).sum(),front_knee_15cm=(val('min_knee_m')>=.15).sum(),
                whole_return_yaw_025=(val('stand_cycle_net_deg')<=.25).sum(),
                whole_return_mean_05=(val('stand_cycle_mean_deg')<=.5).sum(),
                worst_cycle_net_deg=val('stand_cycle_net_deg').max(),
                worst_path_cm=100*val('path_m').max(),
                all_pass=sum(r.get('stand_and_brake_pass')=='True' for r in data),
                worst_final_foot_cm=val('final_foot_error_cm').max() if policy=='return' else '',
                worst_slip_mm=val('slip_m').max()*1000,minimum_knee_cm=val('min_knee_m').min()*100,
                median_extra_contacts=np.median(val('extra_landings')) if policy=='return' else '')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--pair',action='append',nargs=3,required=True,metavar=('GROUP','BEFORE','AFTER'))
    args=p.parse_args();table=[]
    for group,before,after in args.pair:
        pre,post=Path(before),Path(after)
        back=group=='backward'
        filename='comparison.csv' if back else 'scores.csv'
        old,new=rows(pre/filename),rows(post/filename)
        keys=('source','idle_tick','phase','idle_offset_seconds')
        if [tuple(r.get(k) for k in keys) for r in old]!=[tuple(r.get(k) for k in keys) for r in new]:
            raise ValueError(f'{group} different starting conditions')
        for name in (['ramp-0-trace.npz','ramp-1-trace.npz'] if back else ['motion.npz']):
            same_walk(pre/name,post/name)
        original_heading([pre/name for name in (['ramp-0.npz','ramp-1.npz'] if back else ['stop.npz'])],old)
        if not back:same_motor_targets(pre/'final-goals.npz',post/'final-goals.npz')
        for label,data in [('original',old),('return',new)]:table.append(summarize(group,label,data))
    with args.output.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=table[0]);w.writeheader();w.writerows(table)
