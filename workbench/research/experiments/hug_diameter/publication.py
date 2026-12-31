"""Package independently replayed simulation anchors and exact sample evidence.

This command only creates an offline library. It never installs an actor into
a live Sim, Robot or Pilot, and never substitutes an unverified endpoint.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from . import geometry
from .blend import METHODS
from .library import Library, as_bank, command_hash, digest, publish, read
from .tolerance import _verify


def create(root, directory, *, qualification='qualification'):
    fixed = root/'results'
    base = as_bank(root/'reuse/reuse-100.json',fixed/'reuse-100.json',geometry.MANIFEST['anchors'])
    selection = read(fixed/'tight150/selection.json')['cases'][:3]
    index = root/qualification/(qualification+'.json')
    replay = fixed/(qualification+'.json')
    verified = as_bank(index,replay,selection)
    if verified['diameter_mm'] != 150. or base['diameter_mm'] != 100.:
        raise ValueError('Wrong training pair')
    publish(directory,root/'geometry/kernel.js',[base,verified])
    return roundtrip(directory)


def roundtrip(directory):
    library = Library(directory)
    checks = []
    for bank in library.banks:
        for pos,contact in enumerate(bank['contacts']):
            out = library.resolve(*contact['xy_mm'],bank['diameter_mm'])
            if (not out['available'] or not np.array_equal(out['commands'],bank['paths'][pos])
                    or out['contact']['root'] != contact['root'] or out['contact']['feature'] != contact['feature']):
                raise RuntimeError('Anchor was not reproduced exactly')
            checks.append(dict(case=bank['case_ids'][pos],weights=out['weights'],exact=True))
    write(directory/'roundtrip.json',checks)
    return checks


def samples(directory, pairs):
    """Attach replay claims to identical commands, locations and conditions only."""
    library = Library(directory, load_evidence=False)
    rows = {}
    for index,report in pairs:
        spec,raw = read(index),read(report)
        reference = digest(index) == library.banks[0]['input_sha256']
        if ((not reference and spec['library_sha256'] != digest(directory/'banks.json'))
                or spec['input_sha256'] != digest(index.with_suffix('.npz'))):
            raise ValueError('Incompatible library or altered simulation input')
        results = _verify(spec, raw, False, library.banks[0]['profile'])
        report_hash = digest(report)
        d = spec['diameter_mm']
        with np.load(index.with_suffix('.npz'),allow_pickle=False) as z:
            paths,xy=z['commands'],z['xy_mm']
            source = spec['rows']
            if reference:
                if report_hash != library.banks[0]['replay_sha256'] or d != 100:
                    raise ValueError('Incorrect original replay')
                # With alpha=0 the chart and phase variants reduce to D100.
                # Require exact reproduction for each method before attaching.
                source = [dict(r,method=m) for r in source for m in METHODS]
            for r in source:
                if r.get('lane') is None or r['method'] not in (*METHODS, 'relief'):
                    continue
                k = r['lane']
                path,_ = library.generate(r,d,method=r['method'])
                if (not np.array_equal(xy[k],r['xy_mm']) or results[k]['measured_xy_mm'] != r['xy_mm']
                        or not np.allclose(path,paths[k],atol=1e-11,rtol=0)):
                    raise ValueError('Evidence does not certify this command')
                # The legacy D100 control uses the original lattice weights.
                # Even roundoff in an inverse weight can change a contact replay.
                if not np.array_equal(path, paths[k]):
                    if r['method'] == 'd100':
                        continue
                    raise ValueError('Regenerated commands not byte-equivalent to trial')
                key = (d,r['method'],tuple(r['xy_mm']),r['feature'],r['root'])
                row = dict({field:r[field] for field in
                            ('method','q_deg','xy_mm','feature','root','point','rank')},
                           diameter_mm=d,success=results[k]['success'],reason=results[k]['reason'],
                           input_sha256=spec['input_sha256'],lane=k,report_sha256=report_hash,
                           commands_sha256=command_hash(path), hold_s=results[k]['hold_s'])
                if reference or r['method'] in ('d100','relief'):
                    row['weights'] = r['weights']
                previous = rows.setdefault(key,row)
                if any(row[f] != previous[f] for f in ('success','reason','commands_sha256')):
                    raise ValueError('Contradictory evidence for sample')
    write(directory/'samples.json',dict(schema='offline-hug-samples-v1',
         banks_sha256=digest(directory/'banks.json'),samples=list(rows.values())))
    return len(rows)


def write(path,value):
    with path.open('x') as stream:
        json.dump(value,stream,allow_nan=False,separators=(',',':'))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--qualification',default='qualification')
    parser.add_argument('--pair',type=Path,nargs=2,action='append')
    args=parser.parse_args()
    if args.pair:
        print('Verified samples', samples(args.directory,args.pair))
    else:
        print('Verified anchors', len(create(args.root,args.directory,qualification=args.qualification)))
