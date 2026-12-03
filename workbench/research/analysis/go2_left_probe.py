"""Summarize independent exploration draws within each fixed task condition."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def rho(a,b):
    return float(spearmanr(a,b).statistic)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    root=parser.parse_args().directory
    with (root/'probe.csv').open() as f:
        rows=list(csv.DictReader(f))
    summary=[]
    for update in (0,8):
        for motion in (75,90,300):
            with np.load(root/f'traces-{update}-{motion}.npz') as raw:
                state,adv=raw['state'],raw['advantage']
                assert state.shape[1]==32 and raw['noise'].shape[:2]==adv.shape
                np.testing.assert_array_equal(raw['noise'][:,:16],raw['noise'][:,16:])
                seeds=raw['seeds'].tolist()
                assert len(set(seeds))==16
            for pose,start in [('home',0),('capture',16)]:
                group=[r for r in rows if int(r['update'])==update and int(r['ticks'])==motion and r['pose']==pose]
                assert [int(r['seed']) for r in group]==seeds
                def col(k):
                    return np.array([float(r[k]) for r in group])
                along=col('signed_mm')
                sl=slice(start,start+16)
                w,x,y,z=state[0,sl,3:7].T
                yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                left=np.stack((-np.sin(yaw),np.cos(yaw)),axis=-1)
                displacement=np.einsum('tij,ij->ti',state[:motion+1,sl,:2]-state[0,sl,:2],left)*1000
                np.testing.assert_allclose(along,displacement[-1],atol=1e-6,rtol=0)
                # Compare seeds at the same tick so a common start transient cannot drive correlation.
                horizon=10
                correlations=[rho(adv[t,sl],displacement[t+horizon]-displacement[t])
                              for t in range(motion-horizon+1)]
                summary.append(dict(update=update,pose=pose,motion_s=motion*.02,
                                    target_mm=motion*.02*25,left_draws=int((along>0).sum()),
                                    half_target_draws=int((along>=motion*.02*12.5).sum()),
                                    min_mm=along.min(),median_mm=np.median(along),max_mm=along.max(),
                                    motion_return_rho=rho(along,col('motion_return')),
                                    full_return_rho=rho(along,col('episode_return')),
                                    mean_gae_rho=rho(along,col('motion_mean_gae')),
                                    median_tick_gae_next_200ms_rho=np.median(correlations),
                                    falls=sum(r['fall']=='True' for r in group)))
    with (root/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    for r in summary:
        print(r['update'],r['pose'],r['motion_s'],r['left_draws'],r['half_target_draws'],
              *(round(r[k],3) for k in ('min_mm','median_mm','max_mm','motion_return_rho',
                                        'full_return_rho','mean_gae_rho','median_tick_gae_next_200ms_rho')))


if __name__=='__main__':
    main()
