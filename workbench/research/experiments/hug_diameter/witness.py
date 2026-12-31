"""Small repeatable playback subsets for filmed examples and drift diagnosis."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from .library import read
from .reuse import digest,write_batch


def extract(index,output,selection):
    """Preserve the exact command and XY for each selected (method,point,rank)."""
    spec=read(index)
    if digest(index.with_suffix('.npz'))!=spec['input_sha256']:
        raise ValueError('Changed parent recording')
    rows=[]
    with np.load(index.with_suffix('.npz'),allow_pickle=False) as bundle:
        source=bundle['commands']
        commands=[]
        for method,point,rank in selection:
            r,=[r for r in spec['rows'] if (r['method'],r['point'],r['rank'])==(method,point,rank)]
            rows.append(dict(r,parent_lane=r['lane'],lane=len(rows)))
            commands.append(source[r['lane']])
    d=spec['diameter_mm']
    write_batch(output,f'witness-{d:g}',d,rows,commands,parent=digest(index))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a=p.parse_args()
    dest=a.root/'witness'
    extract(a.root/'settle/settle-110.json',dest,
            [(m,i,0) for m in ('phase','q3_only','roll_only','steady') for i in (1,10)])
    extract(a.root/'test/compare-125.json',dest,
            [(m,i,0) for m in ('phase','nearest') for i in (21,1,45)])
    extract(a.root/'frozen/settle-122.5.json',dest,
            [(m,i,0) for m in ('steady','phase') for i in (21,1,45)])
