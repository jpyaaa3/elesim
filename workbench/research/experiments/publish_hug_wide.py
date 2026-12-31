"""Export paired nominal commands and their contiguous, measured XY spokes."""
import json
from pathlib import Path

import numpy as np

from .hug_diameter.wide_library import load_layer_commands
from .hug_diameter.wide_geometry import digest, read


def spokes(row):
    samples = {}
    for p in row['probes']:
        if p['dD'] or not p['radius']:
            continue
        key = (p['direction'], p['radius'], p['mode'])
        if key in samples:
            raise ValueError('Duplicate probe')
        samples[key] = p['capture'] and p['accepted'] and not p['initial_overlap']
    radii = []
    for angle in range(0, 360, 45):
        reach = 0
        for r in (1, 2, 5, 10, 20):
            if not all(samples[angle, r, m] for m in ('fixed', 'planted')):
                break
            reach = r
        radii.append(reach)
    return radii


def export(library, output):
    index = read(library/'index.json')
    if index['solver_profile'] != digest(output.parent/'hug-d100/manifest.json'):
        raise ValueError('Different D100 reference')
    output.mkdir(exist_ok=True)
    for d in range(50,201,5):
        if d == 100:
            continue
        layer = index['layers'][str(d)]
        meta, data = library/f'd{d}.json', library/f'd{d}.npz'
        if (layer['split']!='nominal' or digest(meta)!=layer['meta_sha256']
                or digest(data)!=layer['npz_sha256']):
            raise ValueError('Changed diameter layer')
        rows = read(meta)['rows']
        commands = load_layer_commands(data,d,rows)
        records, paths = [], []
        for row,path in zip(rows,commands,strict=True):
            if row['point'] not in (1,9,21,45) or not row['verified']:
                continue
            record = {k:row[k] for k in ('point','xy_mm','q_deg','root','feature','commands_sha256')}
            p = row['provenance']
            record.update(weights=p['weights'], strategy=p['strategy'], diameter_mm=d, radii_mm=spokes(row))
            records.append(record)
            paths.append(path)
        if len(records)!=4:
            raise ValueError('Incomplete paired evidence')
        np.savez_compressed(output/f'd{d}.npz',commands=paths,rows=json.dumps(records),
                            diameter_mm=d,profile=index['solver_profile'])
    hashes = {str(d):digest(output/f'd{d}.npz') for d in range(50,201,5) if d!=100}
    manifest = output/'manifest.json'
    manifest.write_text(json.dumps(hashes,indent=2)+'\n')
    print('Manifest hash for Pilot:', digest(manifest))


def cylinder_assets(root):
    template = (root/'cylinder_100mm.obj').read_text().splitlines()
    for d in range(50, 201, 5):
        if d == 100:
            continue
        lines = [template[0].replace('0.100', f'{d/1000:.3f}')]
        for line in template[1:]:
            if line.startswith('v '):
                _, x, y, z = line.split()
                line = f'v {float(x)*d/100:.12f} {float(y)*d/100:.12f} {z}'
            lines.append(line)
        (root/f'cylinder_{d}mm.obj').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    cylinder_assets(Path('payload/data/models/objects'))
    export(Path('workbench/evidence/generated/hug-wide-20261216/library'),
           Path('payload/data/policies/hug-wide'))
