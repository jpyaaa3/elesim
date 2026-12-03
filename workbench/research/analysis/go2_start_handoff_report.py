"""Compare actual handoff speed, yaw rate and foot support from a three-way replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_handoff(directory):
    tick=json.loads((directory/'decision.json').read_text())['launch_ticks']
    rows=[]
    for name in ('direct','ramp','ppo'):
        with np.load(directory/f'{name}-trace.npz') as trace:
            heading=trace['heading']
            state=trace['state']
            along=-(state[...,0]*np.cos(heading)+state[...,1]*np.sin(heading))
            loads=trace['foot_loads_n']
            for lane,entry in enumerate(trace['entries']):
                at=tick*2
                before=loads[at-6:at,lane].mean(0)
                after=loads[at:at+6,lane].mean(0)
                # Compare loads with the same phase in the last five full cycles.
                late=np.stack([loads[k*48:k*48+6,lane].mean(0) for k in range(25,30)]).mean(0)
                rows.append(dict(start=name,source=int(entry[0])+1,idle_tick=int(trace['idle_ticks'][lane]),
                                 speed_last_half_mps=(along[tick,lane]-along[tick-12,lane])/.24,
                                 speed_next_half_mps=(along[tick+12,lane]-along[tick,lane])/.24,
                                 body_yaw_rate_at_handoff_deg_s=np.degrees(state[tick,lane,12]),
                                 **{f'{leg}_{when}_N':float(force) for when,forces in
                                    [('before',before),('after',after),('late_same_phase',late)]
                                    for leg,force in zip(('FL','FR','RL','RR'),forces)}))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    rows=read_handoff(args.directory)
    with (args.directory/'handoff.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
