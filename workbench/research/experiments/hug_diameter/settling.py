"""Counterfactuals derived from frozen primary commands, without outcome reads."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from .blend import stabilize,validate
from .library import read, Library
from .reuse import write_batch,digest


def prepare(root,source,destination,*,blind=False):
    """Append an ablation or a predeclared hold correction to the original grid."""
    index=read(source)
    npz=source.with_suffix('.npz')
    d=index['diameter_mm']
    if index['input_sha256']!=digest(npz) or index['library_sha256']!=digest(root/'bank/banks.json'):
        raise ValueError('Changed study or commands')
    with np.load(npz,allow_pickle=False) as z:
        original=z['commands']
    library=Library(root/'bank',load_evidence=False)
    if not all((r['split']=='blind') == blind for r in index['rows']):
        raise ValueError('Wrong split')
    methods={'steady':(1,2)}
    if not blind:
        methods.update(q3_only=(2,),roll_only=(1,))
    rows=[dict(r) for r in index['rows']]
    commands=list(original)
    for r in index['rows']:
        if r['method']!='phase' or 'lane' not in r:
            continue
        reference=original[r['lane']]
        info=r['provenance']
        for name,axes in methods.items():
            cmd=validate(stabilize(reference,info['phase_knots'],info['alpha'],axes=axes))
            if name=='steady' and not np.array_equal(cmd,library.generate(r,d,method=name)[0]):
                raise ValueError('Hold correction differs from published method')
            rows.append(dict(r,method=name,lane=len(commands),controlled_axes=list(axes),
                             parent_lane=r['lane'],provenance=dict(info,method=name)))
            commands.append(cmd)
        if d==125 and not blind:
            # The nearest neighbour tie has two admissible conventions.
            hi=library.banks[1]
            commands.append(validate(np.tensordot(r['weights'],hi['paths'],axes=1)))
            rows.append(dict(r,method='tie_upper',lane=len(commands)-1,
                             provenance=dict(refs=hi['case_ids'],weights=r['weights'])))
    meta={k:v for k,v in index.items() if k not in ('rows','input_sha256','diameter_mm','methods')}
    meta.update(parent_index_sha256=digest(source),prefix_lanes=len(original),
                followup_code={k:digest(Path(__file__).with_name(k)) for k in ('settling.py','blend.py')},
                methods=list(dict.fromkeys(r['method'] for r in rows)))
    # Preregistered blind batch includes the frozen primary controls. For
    # ablations keep the originals (same numerical lane form, separate data).
    name='settle-'+f'{d:g}'
    write_batch(destination,name,d,rows,commands,**meta)
    print(name,len(commands))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('sources',type=Path,nargs='+')
    p.add_argument('--blind',action='store_true')
    args=p.parse_args()
    for source in args.sources:
        prepare(args.root,source,args.destination,blind=args.blind)
