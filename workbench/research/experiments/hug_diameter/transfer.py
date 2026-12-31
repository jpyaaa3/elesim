"""D100-only controls on another chart. Geometry supplies limits, never actions."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import geometry as geom
from .blend import validate
from .reuse import d100, write_batch, digest


def limits(diameter, slope, squeeze, kernel):
    """Release proximal bending for barrel clearance, preserve a fraction of preload.

    slope is deg/mm measured on total bend. The cap on q4 follows the tight
    contact locus at the new final q3. A missing locus is an unsupported method.
    """
    if not 100 <= diameter <= 200:
        raise ValueError('outside_control_study')
    q3, q4 = np.median(np.rad2deg(d100()[:, -1, 2:])*5, axis=0)
    target = q3 + slope*(diameter - 100.)
    start, _ = geom._bands(np.array([q3]),100.,kernel)
    end, _ = geom._bands(np.array([target]),diameter,kernel)
    return (float(target) if slope else None,
            float(max(-180., end[0] - squeeze*(start[0]-q4))))


def transfer(path, q3_floor, q4_floor):
    """Limit closing *after* opening. A ramp at the physical rate never alters Home."""
    out = path.copy()
    out[:,3] = np.maximum(path[:,3],np.deg2rad(q4_floor)/5.)
    if q3_floor is not None:
        # Latest possible ramp to reach the limit at peak opening.
        peak = int(np.argmax(path[:,2]))
        ramp = np.deg2rad(q3_floor)/5. + np.minimum(0, np.arange(len(path))-peak)*geom.MANIFEST['max_step'][2]
        out[:,2] = np.maximum(path[:,2],ramp)
    return validate(out)


DEV = {'raw':None,'cap':(0.,1.),'relief':(.25,1.),'open':(.5,1.),
       'soft':(.25,.65),'shallow':(.5,.65),'tight':(.25,1.25)}


def prepare(root, chart, diameter, output, *, split='development', divisions=6):
    kernel = geom.load_kernel(root/'geometry/kernel.js')
    spec = json.loads(chart.read_text())
    if diameter != spec['diameter_mm']:
        raise ValueError('Requested diameter does not match chart')
    paths = d100()
    grid = geom.grid_solutions(spec['vertices'],diameter,kernel=kernel) if divisions == 8 else geom.lattice(spec['vertices'],divisions)
    if divisions != 8:
        for r, solutions in zip(grid, geom.forward_many([r['q_deg'] for r in grid],diameter,kernel=kernel), strict=True):
            r['solutions'] = solutions
    rows, commands = [], []
    for method, params in DEV.items():
        try:
            pair = None if params is None else limits(diameter,*params,kernel)
            error = None
        except ValueError as exc:
            error = str(exc)
            pair = None
        for r in grid:
            path = np.tensordot(r['weights'],paths,axes=1)
            for rank, candidate in enumerate(r['solutions'] or [{}]):
                row = dict(candidate,point=r['point'],weights=r['weights'],rank=rank,
                           q_deg=r['q_deg'],diameter_mm=diameter,method=method,split=split,limits=pair)
                if error or not candidate:
                    row['unsupported'] = error or 'no_contact_solution'
                else:
                    row['lane']=len(commands)
                    commands.append(transfer(path,*pair) if pair else validate(path))
                rows.append(row)
    key=f'{output.name}-{diameter:g}'
    write_batch(output,key,diameter,rows,commands,chart_sha256=digest(chart),
                divisions=divisions,methods=DEV,anchors_sha256=geom.MANIFEST['files']['anchors.npz'])
    print(key, len(rows), len(commands))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('chart',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('diameters',type=float,nargs='+')
    parser.add_argument('--divisions',type=int,default=6)
    args = parser.parse_args()
    for d in args.diameters:
        prepare(args.root,args.chart/f'lattice-{d:g}.json',d,args.output,divisions=args.divisions)
