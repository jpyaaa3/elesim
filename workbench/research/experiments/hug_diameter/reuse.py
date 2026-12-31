"""Pretraining controls. Never use the observed success of a lane to pick another lane."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from . import geometry as geom

DIAMETERS = (100, 90, 95, 105, 110, 125, 150)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def d100():
    path = geom.POLICY / 'anchors.npz'
    if digest(path) != geom.MANIFEST['files'][path.name]:
        raise ValueError('D100 anchors changed')
    with np.load(path, allow_pickle=False) as src:
        values = src['commands']
    if values.ndim != 3 or values.shape[0] != 3 or values.shape[2] != 4:
        raise ValueError('Expected three four-axis anchors')
    return np.pad(values, ((0, 0), (0, 2001 - values.shape[1]), (0, 0)), mode='edge')


def clearances(xy, diameter, kernel):
    # Only evaluate preparation and rigid housing for an imposed centre.
    # A final-pose collision-free contact solution is a distinct question.
    js = """
console.log(JSON.stringify(INPUT.map(([x,y])=>{
 const p=preparationReport({x,y},D);
 const housing=Math.min(...collisionBodies.map(poly=>diskGap(poly,[-x,y-144.5],D/2)));
 return {...p,housing_gap_mm:housing,blocked:p.blocked||housing<=1};
})));
"""
    source = "const INPUT=" + json.dumps(xy, allow_nan=False) + ", D=" + json.dumps(float(diameter)) + ";\n"
    return json.loads(subprocess.check_output(['node'], text=True, input=source + kernel + '\n' + js, timeout=60))


def write_batch(output, key, diameter, rows, commands, **metadata):
    """Preserve unsupported samples in the index, and give each replay a stable lane id."""
    batch = output / f'{key}.npz'
    index = output / f'{key}.json'
    output.mkdir(exist_ok=True, parents=True)
    if index.exists() or batch.exists():
        raise FileExistsError(f'Batch already exists: {key}')
    lanes = sorted((row for row in rows if row.get('lane') is not None), key=lambda row: row['lane'])
    if [r['lane'] for r in lanes] != list(range(len(commands))):
        raise ValueError('Missing or duplicate lane identifiers')
    sha = None
    if len(commands):
        xy = np.array([r['xy_mm'] for r in lanes], dtype=float)
        measured = np.array([r.get('measured_xy_mm', r['xy_mm']) for r in lanes], dtype=float)
        np.savez_compressed(batch, commands=np.array(commands), xy_mm=xy,
                            measured_xy_mm=measured, diameter_mm=float(diameter))
        sha = digest(batch)
    index.write_text(json.dumps(dict(diameter_mm=diameter, input_sha256=sha, rows=rows, **metadata),
                                ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def prepare(output, envelope=None):
    kernel = geom.load_kernel(envelope)
    grid = geom.lattice()
    qs = [p['q_deg'] for p in grid]
    baseline = geom.forward_many(qs, 100, kernel=kernel)
    if len(grid) != 45 or not all(baseline) or sum(map(len, baseline)) != 64:
        raise ValueError('D100 does not match the reference geometry')
    paths = d100()
    for diameter in DIAMETERS:
        centres = geom.forward_many(qs, diameter, kernel=kernel)
        xy = [group[0]['xy_mm'] for group in baseline]
        prep = clearances(xy, diameter, kernel)
        rows, commands = [], []
        for point, original, candidates, clearance in zip(grid, baseline, centres, prep, strict=True):
            path = np.tensordot(point['weights'], paths, axes=1)
            # D100 reference also checks every alternative centre. At nonzero
            # diameter mismatch keep proposed and fixed XY in separate lanes.
            if diameter != 100:
                row = dict(point, method='fixed_xy', xy_mm=original[0]['xy_mm'],
                           nominal_root=original[0]['root'], preparation=clearance)
                if clearance['blocked']:
                    row['unsupported'] = 'preparation'
                else:
                    row['lane'] = len(commands)
                    commands.append(path)
                rows.append(row)
            if not candidates:
                rows.append(dict(point, method='same_q', rank=0, unsupported='no_contact_solution'))
            for rank, candidate in enumerate(candidates):
                rows.append(dict(point, **{k:v for k,v in candidate.items() if k != 'q_deg'},
                                 method='same_q', rank=rank, lane=len(commands),
                                 nominal_root=original[0]['root']))
                commands.append(path)
        write_batch(output, f'reuse-{diameter}', diameter, rows, commands,
                    kernel_sha256=hashlib.sha256(kernel.encode()).hexdigest(),
                    anchors_sha256=geom.MANIFEST['files']['anchors.npz'], phase='A')
        print(diameter, 'fixed', sum(not p['blocked'] for p in prep), 'eligible q',
              sum(map(bool, centres)), 'lanes', len(commands), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--kernel', type=Path)
    args = parser.parse_args()
    prepare(args.output, args.kernel)
