"""Run the two geometry changes on the same public branches with learned outputs off."""
import json
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from .go2_robust_pair_width import active, audit, require, read, fingerprint, WidthProbe
from .go2_robust_public_replicate import controls, compare_control
from .go2_robust_acceptance_trials import rescore
from .go2_robust_training_audit import delivered
from .go2_robust_order_effect import deadline
from ..experiments.go2_robust_shape_guard import ShapeProbe

PROBES={'wc01':WidthProbe,'sc01':ShapeProbe}


def sources(root,job):
    probe=PROBES[job]
    total=0
    for (_,left),(_,right) in zip(controls(root,'phase1'),controls(root,'phase2'),strict=True):
        with np.load(left) as x,np.load(right) as y:
            compare_control(x,y)
        for path in (left,right):
            folder=path.parents[1]
            with np.load(path) as raw,np.load(folder/'src/home_gait/loaded_stand.npz') as ref:
                c=json.loads(str(raw['case']))
                require(c['split']=='development' and c['ablate']=='off' and c['boot']
                        and not raw['robust_targets'][:,2:26].any(),'not a disabled control')
                log=active(raw,ref['feet'],probe)
                if not len(log):
                    continue
                require(folder.name in ('zv01','zv05'),'unexpected assembly')
                sha=fingerprint(path)
                r,=[r for r in read(folder/'checks/assessment.json')['rows'] if r['sha256']==sha]
                require(r['role']=='off','wrong control role')
                total+=1
                yield c,path,dict(actor=Path(c['robust']['path']).stem,trigger=int(log[0,0]),
                                  passed=r['status']=='PASS',sha=sha)
    require(total==6,'changed control coverage')


def off_score(file,c,raw,stand):
    delivered(raw,c)
    m=rescore(file,c,stand,'off')
    require(m['solver_free'] and m['independent'],'unexpected solver')
    return dict(passed=m['status']=='PASS',sha=fingerprint(file),motion=m,settling=deadline(raw,c,stand))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=audit(folder,sources,PROBES[folder.name],off_score)
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        with np.load(folder/'results'/(a['name']+'.npz')) as left,np.load(folder/'results'/(b['name']+'.npz')) as right:
            compare_control(left,right)
            np.testing.assert_array_equal(left['width_trace'],right['width_trace'])
    (folder/'checks/controls.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    print(len(rows),sum(r['passed_before'] for r in rows),sum(r['after']['passed'] for r in rows))
