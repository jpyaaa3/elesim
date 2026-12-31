"""Select predeclared lanes and retain first contact and fault evidence."""
import json
from pathlib import Path
import sys
import numpy as np


def select(cases):
    if (root/"inverse.json").exists():
        return cases, list(range(len(cases)))
    from d100_offsets import placements
    rows, source = placements(cases)
    if (root/'extra.json').exists():
        extra = json.loads((root/'extra.json').read_text())
        return rows[:-97]+extra, source[:-97]+[len(cases)-1]*len(extra)
    ids = json.loads((root/'subset.json').read_text())
    return [rows[i] for i in ids], [source[i] for i in ids]


def trace(k, top, rc, fault, done, xyz, actual, target, clearance, tracker, touch, wrong, floor, rows):
    from elesim_sim.simulation.contact_metrics import arm_contact_faults
    import torch
    a,b=rc['link_a'],rc['link_b']
    force=rc['force_a'].norm(dim=-1)
    valid=rc['valid_mask']
    cylinder=next(iter(top.object_links))
    hit=valid & ((a==cylinder)|(b==cylinder)) & (force>1e-4)
    if not k:
        trace.seen=torch.zeros_like(done)
        trace.start=xyz.clone()
    first=hit.any(1)&~trace.seen&~done
    trace.seen |= first
    for i in (first|(fault&~done)|(tracker.interrupted&~done)).nonzero().flatten().tolist():
        row=rows[i]
        def contact(j):
            def name(idx):
                if idx == cylinder:
                    return 'object'
                return top.robot_links[idx].name if idx in top.robot_links else 'floor'
            return [k,name(int(a[i,j])),name(int(b[i,j])),float(force[i,j]),
                    float(rc['penetration'][i,j])*1000 if 'penetration' in rc else None,
                    rc['normal'][i,j].tolist(),rc['position'][i,j].tolist()]
        if first[i]:
            row['first']=contact(int((force[i]*hit[i]).argmax()))
        if fault[i]:
            raw={key:value[i].reshape(-1,1,*value.shape[2:]).cpu().numpy()
                 for key,value in rc.items() if key in ('link_a','link_b','force_a','valid_mask','penetration','normal','position')}
            bad=arm_contact_faults(raw,top.roles,top.objects,top.assembly_pairs)
            row['bad']=[contact(j) for j in np.flatnonzero(bad)]
        if tracker.interrupted[i]:
            row['reset']=[k,float(clearance[i]),bool(floor[i]),bool(wrong[i]),touch[i].tolist()]
    if k%10==0:
        summary=torch.cat([actual-target[:,[0,1,2,7]], xyz-trace.start,clearance[:,None],
                           touch,wrong[:,None],tracker.count[:,None]],1).cpu().tolist()
        for row,v in zip(rows,summary):
            row.setdefault('series',[]).append(v)


if __name__=='__main__':
    import d100_grid
    root=Path(sys.argv[1])
    diagnostics=(root/'inverse.json').exists() or (root/'subset.json').exists() or (root/'extra.json').exists()
    d100_grid.replay(root,Path('/opt/elesim/data/models/assemblies/zed-mini/robot.physics.urdf'),
                     offsets=True,free=True,select=select if diagnostics else None,
                     trace=trace if diagnostics and not (root/'sparse').exists() else None)
