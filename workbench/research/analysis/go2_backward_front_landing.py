"""Compare front-leg touchdown and settling in matched 100 Hz backward stop traces."""
import argparse
import csv
from pathlib import Path

import numpy as np


def measure(directory):
    rows={}
    for path in sorted(directory.glob('ramp-[0-9].npz')):
        with np.load(path) as trace:
            for lane,source in enumerate(trace['source']):
                key=(int(source),int(trace['idle'][lane]),int(trace['command_phase'][lane]))
                # Same fixed window from the onset of alignment through the entire hold.
                q=np.rad2deg(trace['joints'][45:,lane][:,[0,1,4,5,8,9]].astype(float))
                second=np.diff(q,n=2,axis=0)
                load=trace['loads'][45:,lane,:2]
                on=load>1.
                z=trace['feet'][45:,lane,:2,2]
                touchdown=~on[:-1]&on[1:]
                speed=np.maximum(-100*np.diff(z,axis=0),0.)
                height=trace['body'][45:,lane,2]
                gap=~on.any(1)
                # The controller uses the previous measured sample to issue a
                # command. Align to the first active sample in the replay.
                active=np.flatnonzero(trace['aligning'][:,lane])
                entry=max(0,int(active[0])-1) if len(active) else 45
                loads=trace['loads'][entry:,lane,:2]
                first=int(trace['first_front'][lane]) if 'first_front' in trace else int(np.argmin(loads[0]))
                free=np.flatnonzero(loads[:,first]<=1.)
                accepted=np.array([],dtype=int)
                if len(free):
                    loaded=(loads[:,first]>=10.) & (np.arange(len(loads))>free[0])
                    accepted=np.flatnonzero(loaded[1:]&loaded[:-1])+1
                other=loads[:,1-first]>1.
                lifted=np.flatnonzero(other[:-1]&~other[1:])+1
                rows[key]=dict(first_front=('FL','FR')[first] if 'first_front' in trace else None,
                               first_loaded_s=(entry+int(accepted[0]))/100 if len(accepted) and 'first_front' in trace else None,
                               opposite_unloaded_s=(entry+int(lifted[0]))/100 if len(lifted) and 'first_front' in trace else None,
                               second_release_command_s=float(trace['second_front_release_s'][lane]) if 'second_front_release_s' in trace else None,
                               both_front_unloaded_ms=int(gap.sum()*10),
                               body_rebound_cm=float(100*(height-np.minimum.accumulate(height)).max()),
                               peak_accel_deg_s2=float(abs(second).max()*10000),
                               rms_accel_deg_s2=float(np.sqrt(np.mean(second**2))*10000),
                               peak_touchdown_cm_s=float(np.max(speed*touchdown)*100),
                               late_unloaded_ms=int((~on[45:]).any(1).sum()*10))
    if len(rows)!=5:raise ValueError('Expected the five adopted backward starts')
    return rows


def braking_rows(path):
    with path.open(newline='') as stream:
        scores={}
        for row in csv.DictReader(stream):
            key=tuple(int(row[field]) for field in ('source','idle_tick','phase'))
            if key in scores:
                raise ValueError(f'Duplicate condition {key} in {path}')
            scores[key]=dict(stop_distance_cm=100*float(row['stop_distance_m']) if row['stop_distance_m'] else None,
                             stop_distance_error_cm=100*float(row['stop_error_m']) if row['stop_error_m'] else None,
                             slip_mm=1000*float(row['slip_m']),min_front_knee_cm=100*float(row['min_knee_m']),
                             cycle_net_deg=row['stand_cycle_net_deg'],cycle_mean_deg=row['stand_cycle_mean_deg'],
                             path_cm=100*float(row['path_m']),stand_s=row['stand_s'],
                             stand_and_brake_pass=row['stand_and_brake_pass'])
    return scores


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('before','after','out'):parser.add_argument(name,type=Path)
    parser.add_argument('--before-scores',type=Path,help='Baseline comparison.csv when stored separately from the traces')
    args=parser.parse_args()
    before,after=measure(args.before),measure(args.after)
    if before.keys()!=after.keys():raise ValueError('Mismatched source, idle tick or brake phase')
    for trace,path in [(before,args.before_scores or args.before/'comparison.csv'),(after,args.after/'comparison.csv')]:
        scores=braking_rows(path)
        if scores.keys()!=trace.keys():
            raise ValueError(f'Score table and traces differ for {path}')
        for key,row in trace.items():
            row.update(scores[key])
    rows=[dict(source=k[0],idle_tick=k[1],phase=k[2],controller=label,**data[k])
          for k in before for label,data in [('before',before),('after',after)]]
    with args.out.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
