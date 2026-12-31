"""Independent public D2 screen and first engine divergence from two collected benchmarks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import os
import shutil

import numpy as np

from .go2_gen2_gate import audit, require
from workbench.research.support.go2_gen2_baseline import baseline
from workbench.tools.bench.runner import verify
from workbench.tools.bench.evidence import digest, write_json

PLAN = "fa8c0e824d64893d34be2fe8bfb158029899cfa9bfc741873311b09638100e95"
STAND = "66f9c60c49e4184efc6c39d67ec5beceabe0044ec46b20a4f0f19790e77e7223"
GPU = "GPU-bad354e5-f275-d990-caab-8aa0025827d1"
NATIVE = "a659690b7de906e93daabad92237c68b75c716040136fc09cd01cdc47f2d36cf"


def screen(run, stand):
    m = verify(run)
    require(m['complete'] and m['accepted'], "acquisition incomplete")
    require(m['executor']['gpu_uuid']==GPU, "wrong GPU")
    require(m['inputs']['cases']['.']['sha256']==PLAN, "different trial plan")
    require(m['inputs']['sim_source']['elesim_sim/robot/go2/home_gait/loaded_stand.npz']['sha256']==STAND,
            'different reference pose')
    data=run/'work/trials'
    engine=data/'engine.json'
    require(engine.exists()==m['scope']['optimized'], "engine registration")
    if engine.exists():
        require(NATIVE in json.loads(engine.read_text()).values(), "native extension")
    receipt=json.loads((data/'receipt.json').read_text())
    require(set(receipt['files'])=={p.name for p in (data/'results').glob('*.npz')}, "result set")
    with TemporaryDirectory(dir=run.parent) as folder:
        root=Path(folder)
        for f in ('plans','src/home_gait','results','logs'):
            (root/f).mkdir(parents=True)
        shutil.copyfile(stand,root/'src/home_gait/loaded_stand.npz')
        (root/'plans/d2.json').write_text(json.dumps(baseline(),indent=2)+'\n')
        out=root/'logs/d2.outputs'
        with out.open('x') as stream:
            for name,sha in sorted(receipt['files'].items()):
                p=data/'results'/name
                require(p.is_file() and not p.is_symlink() and digest(p)==sha,'invalid trial file')
                os.link(p,root/'results'/name)
                print(sha,' results/'+name,file=stream)
        return audit(root,'d2','D2',PLAN,STAND,digest(out))


def costs(run):
    """No extrapolation from these offline costs to a live DDS+camera tick."""
    values=[]
    for x in baseline():
        with np.load(run/'work/trials/results'/(x["name"]+".npz")) as data:
            samples=data['cycle_ms']
            require(len(samples)==len(data['write']) and np.isfinite(samples).all() and
                    np.all(samples>0), "invalid timing")
            values.append(np.column_stack((samples,data["ms"][:,2],data["ms"][:,1])))
    metrics={}
    for key,array in zip(("offline_cycle","physics","control"),np.vstack(values).T):
        p50,p95,p99=np.percentile(array,[50,95,99])
        metrics[key]=dict(ticks=len(array),p50_ms=p50,p95_ms=p95,p99_ms=p99,
                          max_ms=array.max(),over_10ms=int((array>10).sum()))
    return metrics


def compare(left,right):
    record={}
    for c in baseline():
        name=c['name']+'.npz'
        fields={}
        with np.load(left/'work/trials/results'/name) as a,np.load(right/'work/trials/results'/name) as b:
            for key in ('rows','write','motor','stages','fault','boot','attempts','source','pos','quat','servo_gain','knee_z'):
                x,y=a[key],b[key]
                if np.array_equal(x,y):
                    continue
                delta={'shapes':[list(x.shape),list(y.shape)]}
                if x.ndim and x.shape[1:]==y.shape[1:]:
                    n=min(len(x),len(y))
                    i=np.nonzero(x[:n]!=y[:n])[0]
                    delta['first_index']=int(i[0]) if len(i) else n
                    if n and x.size and y.size and x.dtype.kind in 'fiu':
                        delta['max_abs']=float(np.max(abs(x[:n].astype(float)-y[:n])))
                if key=='rows' and len(x) and len(y):
                    for group,section in [('body',slice(1,7)),('support',slice(10,14)),
                                          ('legs',slice(20,44)),('command',slice(56,59))]:
                        d=abs(x[:n,section]-y[:n,section])
                        if d.any():
                            delta[group]=dict(first=int(np.nonzero(d)[0][0]),max_abs=float(d.max()))
                fields[key]=delta
        if fields:
            record[name]=fields
    return dict(different=len(record),registered=32,differences=record)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--stand',type=Path,default=Path('payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz'))
    p.add_argument('--only',choices=['reference','optimized'])
    args=p.parse_args()
    for job in ([args.only] if args.only else ['reference','optimized']):
        result=screen(args.root/job,args.stand)
        write_json(args.root/(job+'-motion.json'),result)
        write_json(args.root/(job+'-timing.json'),costs(args.root/job))
        print(job,result['motion_status'],result['passed'],result['by_direction'])
    if not args.only:
        diff=compare(args.root/'reference',args.root/'optimized')
        write_json(args.root/'differences.json',diff)
        print('raw differences',diff['different'])


if __name__=='__main__':
    main()
