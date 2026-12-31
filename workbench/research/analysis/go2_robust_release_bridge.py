"""Use the existing isolated deceleration switch to separate two changed heads."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_training_audit import RobustControl, observed_outputs, replay
from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_release_load import measure


def audit(root):
    source=root/'xp01'
    results=read(source/'checks/phase.json')
    models=read(root/'checks/brake-only-parent-phase1.json')
    with np.load(source/'src/home_gait/loaded_stand.npz') as data:
        feet=data['feet']
    out=[]
    for ident in ('0','3'):
        traces=[]
        for job,label in [('xe01','xc01'),('xp01','xc01'),('zv01','zq01')]:
            name=f'xe01-{ident}-xc01-off_decel' if job=='xp01' else f'{job}-{ident}-{label}'
            if job=='xp01':
                item,=[x for x in results if x['name']==name]
            else:
                scores=read(root/job/'checks/assessment.json')['rows']
                item,=[x for x in scores if x['role']=='dr-1216201' and x['condition']==ident]
            with np.load(checked_path(root/job,'results/'+name+'.npz',item['sha256'])) as raw:
                traces.append(dict(raw))
        a,b,c=traces
        case=json.loads(str(b['case']))
        require(case['split']=='development' and case['ablate']=='off_decel','not physical removal')
        n=case['n']
        report,=[x for x in models if x['branch']=='dr' and x['name']=='vc11-'+ident]
        path=checked_path(root/'zq01','checks/brake-only.npz',report['sha'])
        controller=RobustControl(dict(mode='context',path=str(path),sha256=report['sha']),feet)
        hybrid=observed_outputs(b,controller,'context')
        original=replay(b,case,source/'plans/xc01.npz',feet,return_estimate=True)
        np.testing.assert_array_equal(original['robust_targets'],hybrid['robust_targets'])
        differences=[]
        for x,y,phase in ((a,b,'decel'),(b,c,'place_')):
            effect=contrast(x,y,role='off',shared_weights=x is a)
            tick=effect['first_write']
            require(effect['next_tick'] and tick>=n and str(y['robust_phase'][tick]).startswith(phase),
                    'not a physical phase change')
            differences.append(effect)
        rows=[]
        for z in traces:
            r=z['rows'][n:]
            last=np.flatnonzero(r[:,9]==0)
            rows.append(dict(roll=measure(z,n),length=len(r)-1,
                             final_hold=int(len(r)-1-last[-1]) if len(r)==221 and len(last) else None))
        out.append(dict(key=case['key'],n=n,rows=rows,differences=differences,
                        numerical_error=float(np.max(abs(hybrid['robust_targets']-b['robust_targets'])))))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    rows=audit(root)
    (root/'checks/release-bridge.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for r in rows:
        print(r['key'],[x['final_hold'] for x in r['rows']],r['numerical_error'])
