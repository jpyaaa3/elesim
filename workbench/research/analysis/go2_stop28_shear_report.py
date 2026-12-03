"""Summarize paired replacement gates and per-command feasibility certificates."""
import argparse
import csv
from pathlib import Path

import numpy as np


def load_scores(folder):
    with (folder/'comparison.csv').open() as f:
        return {(int(row['source']),int(row['idle_tick']),int(row['phase'])):row
                for row in csv.DictReader(f) if row['method']=='ramp'}


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('previous',type=Path)
    cli.add_argument('current',type=Path)
    args=cli.parse_args()
    previous,current=load_scores(args.previous),load_scores(args.current)
    assert previous.keys()==current.keys() and len(current)==288
    paired=[]
    for bank in range(3):
        with np.load(args.current/f'ramp-{bank}.npz') as d:
            stats=d['allocation']
            assert stats.shape==(96,43,2) and np.isfinite(stats).all()
            for key,(error,gap) in zip(zip(d['source'],d['idle'],d['command_phase']),stats.transpose(0,2,1)):
                # 0.1 N in force-equivalent norm (yaw moment divided by 0.25 m).
                met=error<=.1
                impossible=gap>.1
                assert not (met&impossible).any()
                row=dict(source=key[0],idle_tick=key[1],phase=key[2],met_ticks=int(met.sum()),
                         impossible_ticks=int(impossible.sum()),unresolved_ticks=int((~(met|impossible)).sum()),
                         peak_gap_n=float(gap.max()),peak_gap_age_s=.02*int(gap.argmax()))
                for name,r in [('previous',previous[key]),('capped',current[key])]:
                    for metric in ('error_m','hold_s','slip_m','net_deg','passed','path_m','mean_deg',
                                   'hold_yaw_deg','min_knee_m','nonfoot_points_max','upright'):
                        row[f'{name}_{metric}']=r[metric]
                    row[f'{name}_both']=float(r['slip_m'])<=.01 and float(r['net_deg'])<=.25
                paired.append(row)
    write_csv(args.current/'paired.csv',paired)
    ticks=('met_ticks','impossible_ticks','unresolved_ticks')
    phases=[]
    for phase in range(24):
        subset=[r for r in paired if r['phase']==phase]
        phases.append(dict(phase=phase,**{k:sum(r[k] for r in subset) for k in ticks},
                           cases_with_certificate=sum(r['impossible_ticks']>0 for r in subset)))
    write_csv(args.current/'by-phase.csv',phases)
    for name in ('previous','capped'):
        for metric,limit in [('error_m',.05),('hold_s',1.2),('slip_m',.01),('net_deg',.25)]:
            vals=np.array([abs(float(r[f'{name}_{metric}'])) for r in paired if r[f'{name}_{metric}']!=''])
            print(name,metric,(vals<=limit).sum(),np.quantile(vals,[.5,1]) if len(vals) else [])
        print(name,'both',sum(r[name+'_both'] for r in paired),'all',sum(r[name+'_passed']=='True' for r in paired))
    retained=sum(bool(r['previous_hold_s']) and bool(r['capped_hold_s']) for r in paired)
    print('original holds retained',retained)
    print('ticks',{k:sum(r[k] for r in paired) for k in ticks},'cases',sum(r['impossible_ticks']>0 for r in paired))
    print('highest count',sorted(phases,key=lambda r:-r['impossible_ticks'])[:3])


if __name__=='__main__':
    main()
