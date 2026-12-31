"""Audit matched forward gait rollouts with the same controller and two half-tables."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def measurements(directory):
    with (directory/'scores.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    with np.load(directory/'motion.npz') as trace, np.load(directory/'final-goals.npz') as goals:
        force=trace['foot_loads_n'][48:192]
        total=np.maximum(force.sum(-1),1)
        paired=2*(np.minimum(force[:,:,0],force[:,:,3])+np.minimum(force[:,:,1],force[:,:,2]))/total
        # Distinguish alternating diagonals from continuous four-foot loading.
        difference=(force[:,:,[0,3]].sum(-1)-force[:,:,[1,2]].sum(-1))/total
        for i,r in enumerate(rows):
            end=int(goals['stop_tick'][i])
            base=goals['base_rad'][:,i].reshape(-1,3,4)
            previous=np.take(base[36:end-12],[1,0,3,2],axis=-1)
            previous[:,0]*=-1
            np.testing.assert_array_equal(previous,base[48:end])
            assert (int(r['source']),int(r['idle_tick']))==(trace['entries'][i,0]+1,trace['idle_ticks'][i])
            sides=np.sign(difference[:,i][abs(difference[:,i])>.5])
            yield (r['source'],r['idle_tick']),dict(
                cycles=int(r['path28_cycles']),cruise_m_s=float(r['cruise_m_s']),
                path_cm=100*float(r['path28_path']),tick_path_cm=100*float(r['walk_path_m']),
                net_deg=float(r['path28_step']),
                net_2_4_deg=max(abs(float(r[f'entry_net_{j}_deg'])) for j in (2,3,4)),
                paired_load_pct=100*paired[:,i].mean(),dominance_changes=int(np.sum(sides[1:]!=sides[:-1])),
                stop_hold=bool(r['hold_s']),stop_pass=r['passed']=='True')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent',type=Path)
    cli.add_argument('experiment',type=Path)
    cli.add_argument('--intermediate',type=Path)
    cli.add_argument('--pace',type=Path)
    args=cli.parse_args()
    parent=json.loads((args.parent/'refit-best.json').read_text())
    selected=json.loads((args.experiment/'selected.json').read_text())
    assert {k for k in parent.keys()|selected.keys() if parent.get(k)!=selected.get(k)}=={'final_half_rad'}
    output=[]
    for bank in ('selection','holdout','additional','independent','fresh'):
        old_dir=args.parent/('final-'+bank)
        new_dir=args.experiment/bank
        with np.load(old_dir/'motion.npz') as a,np.load(new_dir/'motion.npz') as b:
            for k in ('entries','idle_ticks','stop_ticks'):
                np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_allclose(a['state'][0],b['state'][0],atol=1e-6,rtol=0)
        old,new=dict(measurements(old_dir)),dict(measurements(new_dir))
        assert old.keys()==new.keys() and len(old)==4
        policies={'before':old,'after':new}
        for stage,root in [('transfer',args.intermediate),('pace',args.pace)]:
            if root:
                policies[stage]=dict(measurements(root/bank))
                assert policies[stage].keys()==old.keys()
        for key in old:
            row=dict(bank=bank,source=key[0],idle_tick=key[1])
            for label,conditions in policies.items():
                row.update({f'{label}_{k}':v for k,v in conditions[key].items()})
            output.append(row)
    with (args.experiment/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    for label in policies:
        vals=lambda k:np.array([row[label+'_'+k] for row in output])
        complete=vals('cycles')==30
        print(label,'complete/path/yaw/combined',complete.sum(),(vals('path_cm')<=10).sum(),
              (vals('net_deg')<=.25).sum(),(complete&(vals('path_cm')<=10)&(vals('net_deg')<=.25)).sum())
        for k in ('cruise_m_s','path_cm','tick_path_cm','net_deg','net_2_4_deg','paired_load_pct','dominance_changes'):
            print(k,np.percentile(vals(k),[0,50,100]))
