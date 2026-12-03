"""Pair the stop gates and independently audit the sensed two-landing sequence."""
import argparse
import csv
from pathlib import Path

import numpy as np


def contact_order(load, first, events, pair_load_threshold=65.):
    first_tick, second_tick=2*np.asarray(events,int)
    if not 0<first_tick<second_tick<len(load):
        return False,False
    # Require liftoff then touchdown for each moving leg; the second pair must
    # still be supporting at handover and leave after it. Audit actual 100 Hz loads.
    contact=load>1.
    ordered=True
    continuous=True
    for mask,start,end in [(first,0,first_tick),(~first,first_tick,second_tick)]:
        interval=contact[start:end+1,mask]
        ordered &= bool((~interval).any(0).all() and interval[-1].all())
        continuous &= bool(contact[end:,mask].all())
        for t in (end-2,end):
            pair_load=load[t,mask]
            ordered &= bool((pair_load>8).all() and pair_load.sum()>pair_load_threshold)
    ordered &= bool(contact[first_tick,~first].all())
    return ordered,ordered and continuous


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('previous',type=Path)
    cli.add_argument('current',type=Path)
    cli.add_argument('--pair-load',type=float,default=65.)
    args=cli.parse_args()
    def read(folder):
        with (folder/'comparison.csv').open() as f:
            return {(int(r['source']),int(r['idle_tick']),int(r['phase'])):r
                    for r in csv.DictReader(f) if r['method']=='ramp'}
    old,new=read(args.previous),read(args.current)
    assert old.keys()==new.keys() and len(new)==288
    rows=[]
    for bank in range(3):
        with np.load(args.current/f'ramp-{bank}.npz') as data:
            event,first,loads,feet,head=[data[k] for k in ('landing_events','first_pair','loads','feet','heading')]
            for i,key in enumerate(zip(data['source'],data['idle'],data['command_phase'])):
                events=event[i]
                order,continuous=contact_order(loads[:,i],first[i],events,args.pair_load)
                row=dict(source=key[0],idle=key[1],phase=key[2],
                         first_pair='FL+RR' if first[i,0] else 'FR+RL',
                         first_loaded_s=events[0]*.02 if 0<=events[0]<=110 else '',
                         second_loaded_s=events[1]*.02 if 0<=events[1]<=110 else '',
                         ordered=order,continuous_after_landing=continuous)
                contact=loads[:,i]>1.
                touchdowns=(~contact[:-1]&contact[1:]).sum(0)
                row['exactly_two_pairs']=order and bool((touchdowns==1).all())
                row['ordered_and_held']=order and bool(new[key]['hold_s'])
                row['exact_sequence_and_all_gates']=row['exactly_two_pairs'] and new[key]['passed']=='True'
                end=2*events[1]
                row['four_loaded_at_second']=bool(0<=end<len(contact) and contact[end].all())
                row['four_loaded_next_100ms']=bool(0<=end and end+10<len(contact) and contact[end:end+11].all())
                if 0<=events[1]<=110:
                    actual=feet[2*events[1],i,~first[i],:2]
                    origin=data['body'][0,i,:2]
                    axis=np.array([np.cos(head[i]),np.sin(head[i])])
                    frame=np.column_stack((axis,axis[::-1]*[-1,1]))
                    err=(actual-origin)@frame-data['planned_xy'][i,1,~first[i]]
                    row['second_placement_error_m']=np.linalg.norm(err,axis=1).max()
                else:
                    row['second_placement_error_m']=''
                for name,record in [('previous',old[key]),('two_landing',new[key])]:
                    row.update({name+'_'+k:v for k,v in record.items() if k not in ('source','idle_tick','phase','method')})
                rows.append(row)
    with (args.current/'paired.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in ('first_loaded_s','second_loaded_s','ordered','continuous_after_landing','exactly_two_pairs','ordered_and_held','exact_sequence_and_all_gates'):
        print(name,sum(bool(r[name]) for r in rows))
    for r in [old,new]:
        values=list(r.values())
        for k,cut in [('error_m',.05),('hold_s',1.2),('slip_m',.01),('net_deg',.25)]:
            v=np.array([abs(float(x[k])) for x in values if x[k]])
            print(k,len(v[v<=cut]),np.quantile(v,[.5,1]) if len(v) else '')
        print('upright',sum(x['upright']=='True' for x in values),'nonfoot',sum(float(x['nonfoot_points_max'])>0 for x in values),
              'all',sum(x['passed']=='True' for x in values))


if __name__=='__main__':
    main()
