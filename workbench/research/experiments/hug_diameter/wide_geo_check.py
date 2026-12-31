"""Independent terminal-root check and resolution sensitivity near boundaries."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import geometry as g
from .wide_geometry import Chart, digest, read, save

CHECKS = (50, 60, 75, 83, 84, 85, 90, 100, 125, 150, 170, 175, 200, 225, 240, 245, 250)


def _coefficients(w, radius, kind):
    """Ascending coefficients of z^5 times a real Laurent contact equation.

    z = exp(i*q4/5). The local endpoint is 50i times z + ... + z^5,
    the normal is z^5, w is the centre in the second-segment base frame.
    On |z|=1, conjugating z is inversion. A line (side) or squared-distance
    (corner) residual therefore has powers -5 through +5.
    """
    coef = np.zeros((len(w), 11), complex)
    if kind == 'side':
        coef[:, 0] = w / 2
        coef[:, 1:5] = -25j
        coef[:, 5] = -radius - 35.46
    else:
        position = {'tip': 89., 'heel': -38.627811}[kind]
        delta = np.full((len(w), 6), -50j)
        delta[:, 0] = w
        delta[:, -1] -= 35.46 + 1j * position
        for k in range(6):
            coef[:, k] = np.sum(delta[:, :k + 1] * delta[:, 5 - k:].conj(), axis=1)
        coef[:, 5] -= radius ** 2
    coef[:, 6:] = coef[:, :5][:, ::-1].conj()
    return coef


def candidates(xy, diameter, kind):
    """Use the proximal circle and all finite polynomial roots, independent of Newton seeds."""
    c = -xy[:, 0] + 1j * (xy[:, 1] - g.MANIFEST['solver_origin_offset_mm'])
    radius = diameter / 2
    a = radius + 35.
    q3 = 10 * np.arctan(50 * (c.real - a) / (a * a - c.real**2 - (c.imag + 25)**2))
    w = c * np.exp(-1j * q3) - 50j * sum(np.exp(1j * q3 * k / 5) for k in range(-4, 1))
    coef = _coefficients(w, radius, kind)
    if np.any(abs(coef[:, -1]) < 1e-9):
        raise ValueError('Degenerate terminal polynomial')
    companion = np.zeros((len(w), 10, 10), complex)
    companion[:, 1:, :-1] = np.eye(9)
    companion[:, 0, :] = -coef[:, -2::-1] / coef[:, 10, None]
    roots = np.linalg.eigvals(companion)
    arg = np.angle(roots)
    i, j = np.nonzero((abs(abs(roots) - 1) < 1e-6) & (arg < 0) & (arg >= -np.pi / 5 - 1e-9))
    q4 = np.maximum(-np.pi, 5 * arg[i, j])
    return i, np.rad2deg(np.column_stack([q3[i], q4]))


def polynomial_hits(xy, diameter, kernel):
    for kind in ('side', 'tip', 'heel'):
        index, q = candidates(xy, diameter, kind)
        for k in range(0, len(q), 4096):
            part = q[k:k + 4096]
            groups = g.forward_many(part, diameter, kernel=kernel)
            for j, hits in zip(index[k:k + len(part)], groups, strict=True):
                for h in hits:
                    if h['feature'] == kind and np.linalg.norm(xy[j] - h['xy_mm']) < 1e-4:
                        yield (tuple(xy[j]), kind, h['root']), h['q_deg']


def independent(chart, directory, d):
    path = directory / f'd{d}-xy.npz'
    with np.load(path, allow_pickle=False) as z:
        pixel = z['xy_mm'][z['pixel_id']]
        reference = {(tuple(x), str(k), int(r)): q for x, k, r, q in zip(
            pixel, z['feature'], z['root'], z['q_deg'], strict=True)}
    if len(reference) != len(pixel):
        raise ValueError('Unexpected multiple q for a pixel and signed feature')
    xy = g._xy_candidates(d, 1.)
    found = {}
    for key, q in polynomial_hits(xy, d, chart.kernel):
        if key in found and np.max(abs(np.subtract(found[key], q))) > 1e-5:
            raise ValueError('Distinct polynomial roots at a common signed feature')
        found[key] = q
    v = read(directory / f'lattice-{d}.json')['vertices']

    def discrepancies(a, b):
        return [dict(xy_mm=list(key[0]), feature=key[1], root=key[2], q_deg=list(q),
                     in_chart=bool(g.triangle.contains(v, np.array([q]))[0]))
                for key, q in a.items() if key not in b or np.max(abs(np.subtract(q, b[key]))) > 1e-5]

    return dict(diameter_mm=d, raster_sha256=digest(path), analytic_candidates=len(xy),
                solver_roots=len(reference), polynomial_roots=len(found),
                polynomial_only=discrepancies(found, reference), solver_only=discrepancies(reference, found))


def _pixels(path, v):
    with np.load(path, allow_pickle=False) as z:
        xy = z['xy_mm']
        count = np.bincount(z['pixel_id'][g.triangle.contains(v, z['q_deg'])], minlength=len(xy))
        return set(map(tuple, np.floor(xy))), Counter(map(tuple, np.floor(xy[count == 1])))


def refined(directory, d, step):
    """Centre and every sub-centre accepted once. This is empirical quadrature."""
    v = read(directory / f'lattice-{d}.json')['vertices']
    coarse = directory / f'd{d}-xy.npz'
    finer = directory / f'xy-{step:g}mm/d{d}-xy.npz'
    all_coarse, unique_coarse = _pixels(coarse, v)
    all_fine, unique_fine = _pixels(finer, v)
    n = sum(unique_fine[p] == round(1 / step**2) for p in unique_coarse)
    den = len(all_coarse | all_fine)
    return dict(diameter_mm=d, step_mm=step, conservative_chart_cells=n,
                union_cells=den, fraction=n / den, fine=read(finer.with_suffix('.json')))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    chart = Chart(args.study)
    directory = args.directory

    def check(d):
        return independent(chart, directory, d)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = []
        for data in pool.map(check, CHECKS):
            print(data['diameter_mm'], len(data['polynomial_only']), len(data['solver_only']), flush=True)
            results.append(data)
    report = dict(kernel_sha256=chart.kernel_sha256, independent=results,
                  resolution=[refined(directory, d, .5) for d in
                              sorted({*range(50, 100, 5), *range(205, 251, 5), 81, 82, 83, 84, 86, 248, 249})]
                  + [refined(directory, d, .25) for d in (50, 250)])
    save(directory / 'checks.json', report)


if __name__ == '__main__':
    main()
