"""Cross-check the spacing of the empirical map on different command folds."""
import json
from pathlib import Path
import numpy as np
from .go2_wrench_map import arm_data, performance, COUNTS, distances, select, describe, numbers

PAIRS=(('WQ','SE'),('AQ','DE'),('WE','DQ'),('SQ','AE'))


def limits(x,v):
    return performance(distances(x,v,COUNTS))


def phase_counts(a, mask, v):
    y=distances(a['wrench'][mask],v,COUNTS)
    phases=a['phase'][mask]
    return dict(all=performance(y),phases={k:performance(y[:,phases==k]) for k in np.unique(phases)})


def main(folder):
    moving=dict(np.load(folder/'moving.npz',allow_pickle=False))
    impacts=dict(np.load(folder/'impacts.npz',allow_pickle=False))
    runs=json.loads((folder/'runs.json').read_text())
    stable=np.array([not t['fault'] for t in runs])[moving['run']] & (moving['tilt']<=15.)
    cases=[]
    for i in range(4):
        train=PAIRS[i]+PAIRS[(i+1)%4]
        test=PAIRS[(i+3)%4]
        mask=np.isin(moving['key'],train)&stable
        x=moving['wrench'][mask]
        v=x[select(x,max(COUNTS))]
        scores=phase_counts(moving,np.isin(moving['key'],test),v)
        p=impacts['peak'][np.isin(impacts['key'],train)]
        b=p[select(p,max(COUNTS))]
        shock=limits(impacts['peak'][np.isin(impacts['key'],test)],b)
        cases.append(dict(train=train,test=test,moving=scores,impact=shock))
        print('fold',i,flush=True)
    # The same geometry evaluated on fixed-base reactions, including 3 kg.
    # A good fit here does not make moving anchors valid controllers for those arms.
    v=np.asarray([r['wrench'] for r in json.loads((folder/'moving-anchors.json').read_text())])
    held=arm_data(folder,True)
    arm={mode:limits(held['wrench'][(held['split']==2)&(held['mode']==mode)],v)
         for mode in ('0','G','H')}
    # Zero-order hypothetical demand. Impact moment transported about the same
    # origin, no double-counting of the impacted dynamics, no post-impact rollout.
    idx={(runs[r]['sha256'],t):i for i,(r,t) in enumerate(zip(moving['run'],moving['tick'])) if runs[r]['task']=='screen'}
    sel=[idx[p,t] for p,t in zip(impacts['sha256'],impacts['peak_tick'],strict=True)]
    mixed=moving['wrench'][sel]+impacts['peak']
    matching_split=np.array_equal(moving['split'][sel],impacts['split'])
    if not matching_split:
        raise ValueError('mixed holdout mismatch')
    lab=impacts['split']
    candidates=np.flatnonzero((lab==0)&stable[sel])
    ids=candidates[select(mixed[candidates],max(COUNTS))]
    joint=mixed[ids]
    mix=dict(distribution=describe(mixed),moving_only=limits(mixed[lab==2],v),
             own_validation=limits(mixed[lab==1],joint),own_test=limits(mixed[lab==2],joint))
    (folder/'shared.json').write_text(json.dumps(dict(folds=cases,arm=arm,mixed=mix),allow_nan=False))
    (folder/'mixed-anchors.json').write_text(json.dumps([dict(upper_tick=int(impacts['peak_tick'][k]),
            impulse_index=int(k),wrench=mixed[k].tolist(),upper=moving['wrench'][sel[k]].tolist(),
            **{key:val[k].tolist() for key,val in impacts.items()}) for k in ids],allow_nan=False))


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1])/'v2-review1255')
