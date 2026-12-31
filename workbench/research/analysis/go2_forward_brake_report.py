"""Compare physically measured two-landing braking with a matched frozen walking baseline."""
import argparse
import csv
from pathlib import Path
import numpy as np


def measurements(path):
    with (path/'scores.csv').open() as stream:
        return list(csv.DictReader(stream))


def rank(rows):
    def v(name):
        return np.array([float(r[name]) if r[name] else np.nan for r in rows])
    slip=v('slip_m')
    distance=np.abs(v('error_m'))
    hold=np.isfinite(v('hold_s'))
    events=(v('first_landing_s')>=0)&(v('second_landing_s')>v('first_landing_s'))
    required=hold&events&(distance<=.05)&(np.abs(v('stop_error_m'))<=.05)
    loss=20*~hold+5*~events+80*np.maximum(distance-.048,0)+100*np.maximum(slip-.009,0)
    return (-(required&(slip<=.01)).sum(),-required.sum(),float(loss.max()+loss.mean()),float(slip.mean()))


def summary(rows):
    def values(key):
        return np.array([float(row[key]) if row[key] else np.nan for row in rows])
    hold=np.isfinite(values('hold_s'))
    stop_error=np.abs(values('stop_error_m'))
    final_error=np.abs(values('error_m'))
    distance=(stop_error<=.05)&(final_error<=.05)
    slip=values('slip_m')*1000
    return dict(starts=len(rows),distance=int(distance.sum()),hold=int(hold.sum()),
                slip=int((slip<=10).sum()),all_three=int((hold&distance&(slip<=10)).sum()),
                median_slip_mm=np.median(slip),max_slip_mm=slip.max(),
                stop_min_cm=100*np.nanmin(values('stop_distance_m')),
                stop_max_cm=100*np.nanmax(values('stop_distance_m')),
                hold_min_s=np.nanmin(values('hold_s')),hold_max_s=np.nanmax(values('hold_s')),
                max_distance_error_cm=100*np.nanmax(np.maximum(stop_error,final_error)),
                min_knee_cm=100*values('min_knee_m').min(),max_net_deg=values('net_deg').max(),
                yaw_pass=int((values('net_deg')<=.25).sum()),
                full_stop_pass=sum(row['passed']=='True' for row in rows))


def compare(base,new):
    before,after=measurements(base),measurements(new)
    if [(r['source'],r['idle_tick']) for r in before]!=[(r['source'],r['idle_tick']) for r in after]:
        raise ValueError('Different start banks')
    with np.load(base/'motion.npz') as a,np.load(new/'motion.npz') as b:
        end=int(a['stop_ticks'][0])
        np.testing.assert_array_equal(a['stop_ticks'],b['stop_ticks'])
        np.testing.assert_array_equal(a['state'][:end+1],b['state'][:end+1])
        np.testing.assert_array_equal(a['foot_loads_n'][:end*2],b['foot_loads_n'][:end*2])
    with np.load(base/'final-goals.npz') as a,np.load(new/'final-goals.npz') as b:
        np.testing.assert_array_equal(a['motor_rad'][:end],b['motor_rad'][:end])
    with np.load(new/'stop.npz') as data:
        loads=data['loads']
    rows=[]
    for lane,(old,revised) in enumerate(zip(before,after)):
        first=int(round(100*float(revised['first_landing_s'])))
        second=int(round(100*float(revised['second_landing_s'])))
        actual=loads[:,lane]
        diag_a=np.array([0,3]);diag_b=np.array([1,2])
        if actual[0,diag_a].sum()>actual[0,diag_b].sum():
            diag_a,diag_b=diag_b,diag_a
        confirmed=(0<first<second<len(actual))
        if confirmed:
            for start,end,pair in [(0,first,diag_a),(first,second,diag_b)]:
                block=actual[start:end+1,pair]
                confirmed &= (block<=1).any(0).all() and (block[-1]>1).all() and block[-1].sum()>25
        if not confirmed:
            raise ValueError(f'Unconfirmed physical landing at lane {lane}')

        row=dict(landings_verified=bool(confirmed),source=old['source'],idle_tick=old['idle_tick'],idle_offset_s=old.get('idle_offset_seconds',0))
        for label,item in [('before',old),('after',revised)]:
            for k in ('target_m','stop_distance_m','distance_m','error_m','stop_error_m','hold_s','slip_m','net_deg','mean_deg','hold_yaw_deg','min_knee_m','path_m','nonfoot_points_max','upright','passed'):
                row[label+'_'+k]=item[k]
        for k in ('first_landing_s','second_landing_s'):
            row[k]=revised[k]
        rows.append(row)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('directories',nargs='+',type=Path)
    a=p.parse_args()
    rows=[]
    totals=[]
    for base,new in zip(a.directories[::2],a.directories[1::2],strict=True):
        rows.extend(compare(base,new))
        for label,path in [('before',base),('after',new)]:
            totals.append(dict(bank=base.name,controller=label,**summary(measurements(path))))
    with a.out.with_name(a.out.stem+'-summary.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=totals[0]);w.writeheader();w.writerows(totals)
    with a.out.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
