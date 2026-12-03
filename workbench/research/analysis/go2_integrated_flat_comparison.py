"""Score the canonical 26 trials in an integrated replay against archived CTS and MPC."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from go2_flat_comparison import CASES, measure


def score(trace,pose,policy):
    rows=[]
    for i,case in enumerate(CASES):
        t=trace[:,i]
        metrics=measure(t,case)
        cmd=t[100,13:16]
        axis=int(np.argmax(abs(cmd)))
        direction=float(np.sign(cmd[axis]))
        metrics['correct_crawl']=bool(direction*metrics[('vx','vy','wz')[axis]]>0) if case.startswith('crawl_') else None
        if axis<2 and direction and case!='transition':
            w,x,y,z=t[100,3:7]
            yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            c,s=np.cos(yaw),np.sin(yaw)
            unit=(c,s) if axis==0 else (-s,c)
            metrics['distance_mm']=float(direction*(t[400,:2]-t[100,:2])@unit*1000)
        else:
            metrics['distance_mm']=None
        rows.append(dict(policy=policy,pose=pose,case=case,**metrics))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('integrated',type=Path)
    parser.add_argument('cts_dir',type=Path)
    parser.add_argument('mpc_dir',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rows=[]
    with np.load(args.integrated) as candidate:
        t=candidate['trace']
        if t.shape[0]!=650 or t.shape[1]%2 or t.shape[2]!=28:
            raise ValueError('Expected two equal posture groups in the integrated replay')
        for pose,group in zip(('home','capture'),np.split(t,2,axis=1)):
            canonical=group[:,:len(CASES)]
            rows.extend(score(canonical,pose,'integrated'))
            for policy,folder in [('cts',args.cts_dir),('mpc',args.mpc_dir)]:
                with np.load(folder/f'{policy}-{pose}.npz') as reference:
                    ref=reference['trace']
                    assert canonical.shape==ref.shape and np.isfinite(canonical).all() and np.isfinite(ref).all()
                    np.testing.assert_array_equal(canonical[:,:,13:16],ref[:,:,13:16])
                    np.testing.assert_allclose(canonical[0],ref[0],atol=1e-5,rtol=0)
                    rows.extend(score(ref,pose,policy))
    summary={}
    for policy in ('cts','mpc','integrated'):
        group=[r for r in rows if r['policy']==policy]
        stop=[r['stop_mm'] for r in group if r['case']!='idle']
        crawl=[r for r in group if r['correct_crawl'] is not None]
        assert len(crawl)==8 and len(stop)==24
        summary[policy]=dict(crawl_signs=sum(r['correct_crawl'] for r in crawl),
            crawl_wrong=[(r['pose'],r['case']) for r in crawl if not r['correct_crawl']],
            walk_vx=[r['vx'] for r in group if r['case']=='walk'],
            median_stop_mm=float(np.median(stop)),max_stop_mm=max(stop),
            worst_stop=[(r['pose'],r['case']) for r in group if r['stop_mm']==max(stop)],
            falls=int(sum(r['max_tilt_deg']>=60 or r['min_z_m']<.15 for r in group)))
    with (args.output/'canonical.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (args.output/'canonical.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
