"""Reproducible XY pixel maps. Store unique solver centres separately from roots."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io

import numpy as np

from . import geometry as g
from .wide_geometry import Chart, digest, read, save


def write_arrays(path, **arrays):
    data = io.BytesIO()
    np.savez_compressed(data, **arrays)
    if path.exists():
        with np.load(path, allow_pickle=False) as prior:
            if set(prior) != set(arrays) or any(not np.array_equal(prior[k], a) for k, a in arrays.items()):
                raise ValueError(f'Conflicting output at {path}')
    else:
        with path.open('xb') as stream:
            stream.write(data.getbuffer())


def coverage(raster, vertices):
    result = g.area_metrics(raster, {'study': vertices})
    centre = raster['pixel_id']
    n = len(raster['xy_mm'])
    inside = g.triangle.contains(vertices, raster['q_deg'])
    count = np.bincount(centre[inside], minlength=n)
    result.update(ambiguous_xy=int((np.bincount(centre, minlength=n) > 1).sum()),
                  ambiguous_in_chart=int((count > 1).sum()),
                  unique_in_chart_mm2=float((count == 1).sum() * result['step_mm'] ** 2))
    return result


def reference(chart, diameter, step):
    """Reuse archived pixels only with the same kernel, diameter, resolution and SHA."""
    if step == 1 and diameter in range(90, 201, 5):
        source = chart.study / f'geometry/d{diameter}-xy.npz'
        meta = read(chart.study / 'geometry/inputs.json')
        if meta['kernel_sha256'] != chart.kernel_sha256 or meta['xy_step_mm'] != step:
            raise ValueError('Wrong geometry reference settings')
        if diameter >= 100:
            folder = 'chart-tight' if diameter <= 150 else 'chart-extended'
            slices = read(chart.study / folder / 'summary.json')['slices']
            expected = next(r['xy']['raster_sha256'] for r in slices if r['diameter_mm'] == diameter)
            if digest(source) != expected:
                raise ValueError('Source raster hash mismatch')
            with np.load(source, allow_pickle=False) as z:
                return dict(z), expected
    return g.xy_raster(diameter, step_mm=step, kernel=chart.kernel), None


def scan(chart, output, diameter, step=1.):
    d = int(diameter)
    if d != diameter or not 50 <= d <= 250:
        raise ValueError('Expected integer D in 50 through 250')
    lattice = output / f'lattice-{d}.json'
    vertices = read(lattice)['vertices']
    target = output if step == 1 else output / f'xy-{step:g}mm'
    target.mkdir(parents=True, exist_ok=True)
    path = target / f'd{d}-xy.npz'
    report = path.with_suffix('.json')
    if report.exists():
        data = read(report)
        if (data['raster_sha256'] != digest(path) or data['kernel_sha256'] != chart.kernel_sha256
                or data['lattice_sha256'] != digest(lattice) or data['diameter_mm'] != d
                or data['step_mm'] != step):
            raise ValueError(f'Inconsistent resumed scan at {path}')
        return data
    raster, source = reference(chart, d, step)
    if float(raster['area_step_mm']) != step:
        raise ValueError('Unexpected raster step')
    write_arrays(path, **raster)
    data = dict(diameter_mm=d, kernel_sha256=chart.kernel_sha256, lattice_sha256=digest(lattice),
                raster_sha256=digest(path), source_sha256=source,
                analytic_candidates=len(g._xy_candidates(d, step)), **coverage(raster, vertices))
    save(report, data)
    return data


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--diameters', nargs='+', type=int)
    parser.add_argument('--step', type=float, default=1)
    args = parser.parse_args(argv)
    chart = Chart(args.study)
    # Prioritize the 41 benchmark cuts. Each completed file can be reused.
    ds = args.diameters or [*range(50, 251, 5), *(d for d in range(50, 251) if d % 5)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(lambda d: scan(chart, args.output, d, args.step), ds):
            print(result['diameter_mm'], result['valid_mm2'], result['unique_in_chart_mm2'],
                  result['ambiguous_in_chart'], flush=True)


if __name__ == '__main__':
    main()
