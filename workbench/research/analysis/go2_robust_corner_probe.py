"""Reconstruct the first completed diagonal's force reserve and actual motor change."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_training_audit import delivered, replay


def first_swing(z, stand):
    start, = [row for row in z['landing_log'] if row[4]==1 and row[7] and int(row[5]).bit_count()==1]
    k, stamp, leg, toe = int(start[0]), int(start[1]), int(start[3]), 3-int(start[3])
    if int(start[5]) != 1<<toe:
        return None
    require(stamp == k-2 and start[2] == stamp-1, 'expected 20ms observations')
    old, now = z['robust_feedback'][k-1:k+1,12:16]
    available = now[toe]-2.*max(0., old[toe]-now[toe])
    share = 0.
    if now.sum() > 20. and min(old[toe], now[toe]) > 5.:
        share = np.clip(1.-4.*max(available-5., 0.)/now.sum(), 0., .55)
    # Domain.stand temporarily swaps in the capture reference for scoring.
    # LoadedFinish receives the restored HomeGait reference for preload.
    ref = stand['joints']
    preload = z['stand'].reshape(4,3)[toe]-ref.reshape(3,4).T[toe]
    delta = np.clip(share*preload, -.03, .03)
    return k, toe, share, delta


def audit(folder, dry):
    prior = folder.parent/'aq06'
    plan = folder/'plans/aq07.json'
    sha = fingerprint(plan)
    require(sha=='948fbfa9251be3a5c917b30dbd34ed44c428405bc420b83586efd3e9f1a8ce53','plan')
    originals = {r['name']:r for r in read(prior/'checks/destination.json')}
    parents = {p['name']:p for p in read(prior/'plans/aq06.json') if p['destination_probe']}
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        stand = dict(z)
    out = []
    for case in read(plan):
        name, enabled = case['name'], case['corner_probe']
        parent = name.rsplit('-',1)[0]
        p = parents[parent]
        require(case==dict(p,name=name,corner_probe=enabled),'changed trial')
        actor = folder/'plans'/Path(p['robust']['path']).name
        baseline = prior/'results'/(parent+'.npz')
        require(fingerprint(actor)==p['robust']['sha256'] and
                fingerprint(baseline)==originals[parent]['sha256'],'input digest')
        with np.load(baseline,allow_pickle=False) as z:
            old = dict(z)
        initial = first_swing(old, stand)
        k, toe, share, delta = initial if initial is not None else (None,None,0.,np.zeros(3))
        record = dict(name=name,tick=k,toe=toe,share=float(share),max_rad=float(abs(delta).max()))
        out.append(record)
        if dry:
            continue
        path = folder/'results'/(name+'.npz')
        with np.load(path,allow_pickle=False) as z:
            raw = dict(z)
        require(json.loads(str(raw['case']))==dict(case,boot=True) and
                str(raw['plan_hash'])==sha,'trial registration')
        delivered(raw,case)
        record['replay'] = replay(raw,case,actor,stand['feet'])
        log = raw['corner_log']
        if initial is None:
            require(not len(log),'spurious retention')
        else:
            require(len(log)>0,'missing preload history')
            duration = int(log[0,4])
            require(duration==12 or (3-toe<2 and duration==10),'swing duration')
            for i,row in enumerate(log):
                w = np.clip(min(i+1,duration-i-1)/3.,0.,1.)
                np.testing.assert_allclose(row,np.r_[k+i,k+i-2,toe,i+1,duration,share,w*delta],
                                           atol=1.e-7,rtol=1.e-7)
            require(len(log)>=duration or str(raw['fault']),'incomplete preload')
        if not enabled or not delta.any():
            for field in ('rows','stages','write','robust_targets','landing_log'):
                np.testing.assert_array_equal(raw[field],old[field])
        else:
            np.testing.assert_array_equal(raw['rows'][:k+1],old['rows'][:k+1])
            np.testing.assert_array_equal(raw['write'][:k],old['write'][:k])
            changed = raw['write'][k,7:]-old['write'][k,7:]
            expected = np.zeros((4,3))
            expected[toe] = delta/3.
            np.testing.assert_allclose(changed,expected.ravel(),atol=1.e-7,rtol=1.e-7)
            require(not np.array_equal(raw['rows'][k+1,1:56],old['rows'][k+1,1:56]),'no response')
        if initial is not None:
            record['unloaded'] = [int((z['rows'][k+1:k+13,10+toe]<=5.).sum()) for z in (old,raw)]
        role = 'off' if 'ablate' in p else 'dr' if 'ct01' in name else 'nominal'
        record.update(sha256=fingerprint(path),score=rescore(path,p,stand,role))
    return out


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--dry',action='store_true')
    args=parser.parse_args()
    result=audit(args.folder,args.dry)
    path=args.folder/'checks'/('dry.json' if args.dry else 'corner.json')
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for r in result:
        s=r.get('score',{})
        print(r['name'],r['tick'],r['toe'],round(r['share'],3),r.get('unloaded'),
              s.get('roll'),s.get('final_hold'),s.get('status'),s.get('reason'))
