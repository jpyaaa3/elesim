"""Static C-contact charts for 50–250 mm. Pure geometry, no physics labels."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json

import numpy as np

from . import geometry as g

# Each row supplies three total q3 angles and the corresponding q4 fractions
# along the unique *local* admissible interval. 0 is tight, 1 is loose.
# Chosen from q scans only. A spans the upper edge, B the tight edge, C the
# shallow bend. At small D the q4 stop truncates B and C. Their q3 coordinates
# must then move toward A so the sampled triangle still fits the band.
OUTER_KNOTS = {
    50: ((-69., -75., -51.), (.91, .09, .23)),
    60: ((-76., -76., -41.), (.93, .06, .20)),
    75: ((-84., -76., -22.), (.93, .06, .24)),
    85: ((-87., -74., -15.), (.92, .06, .18)),
    90: ((-87., -71., -18.), (.67, .06, .19)),
    95: ((-89., -68., -14.), (.55, .06, .30)),
    215: ((-64., -37., -16.), (.79, .05, .68)),
    235: ((-51., -38., -22.), (.86, .07, .73)),
    245: ((-44.5, -37.5, -27.), (.86, .07, .73)),
    250: ((-41., -37., -30.), (.86, .07, .73)),
}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    encoded = (json.dumps(obj, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError(f'Conflicting output at {path}')
        return
    with path.open('xb') as stream:
        stream.write(encoded)


class Chart:
    """Preserve the three previous knots, including their ABC correspondence."""

    def __init__(self, study):
        self.study = Path(study)
        self.kernel = g.load_kernel(self.study / 'geometry/kernel.js')
        self.kernel_sha256 = hashlib.sha256(self.kernel.encode()).hexdigest()
        self.anchors = {}
        self.knots = {d: np.asarray(value) for d, value in OUTER_KNOTS.items()}
        for folder, ends in [('chart-tight', (100, 150)), ('chart-extended', (150, 200))]:
            report = read(self.study / folder / 'summary.json')
            if (report['kernel_sha256'] != self.kernel_sha256 or
                    tuple(r['diameter_mm'] for r in report['anchors']) != ends):
                raise ValueError(f'Unexpected reference chart {folder}')
            for anchor in report['anchors']:
                d, v = anchor['diameter_mm'], anchor['vertices']
                if not np.array_equal(v, self.anchors.setdefault(d, v)):
                    raise ValueError('Conflicting D150 charts')
        if not np.array_equal(self.anchors[100], g.D100_VERTICES):
            raise ValueError('Unexpected D100 contacts')
        for d, v in self.anchors.items():
            fractions = g.band_coordinates(v, d, kernel=self.kernel)
            self.knots[d] = np.stack([np.asarray(v)[:, 0], fractions])

    def vertices(self, diameter_mm):
        d = float(diameter_mm)
        if not 50 <= d <= 250:
            raise ValueError('Expected 50 to 250 mm')
        if d in self.anchors:
            return np.asarray(self.anchors[d]).tolist()
        a = max(i for i in self.knots if i <= d)
        b = min(i for i in self.knots if i >= d)
        if 100 < d < 200:
            return g.band_vertices(d, self.anchors[a], self.anchors[b], a, b, kernel=self.kernel,
                                   coordinates=(self.knots[a][1], self.knots[b][1]))
        alpha = (d - a) / (b - a) if b > a else 0.
        q3, fraction = (1 - alpha) * self.knots[a] + alpha * self.knots[b]
        lo, hi = g._bands(q3, d, self.kernel)
        v = np.column_stack((q3, lo + fraction * (hi - lo)))
        if g.signed_area(v) <= 1e-8:
            raise ValueError('Degenerate or folded chart')
        return v.tolist()

    def lattice(self, diameter_mm):
        d = float(diameter_mm)
        v = self.vertices(d)
        return dict(diameter_mm=int(d) if d.is_integer() else d, vertices=v,
                    lattice=g.grid_solutions(v, d, kernel=self.kernel))


def write_charts(chart, output, diameters, workers=2):
    output.mkdir(parents=True, exist_ok=True)

    def record(d):
        result = chart.lattice(d)
        name = f'lattice-{d:g}.json'
        if 100 <= d <= 200:
            source = chart.study / ('chart-tight' if d <= 150 else 'chart-extended') / name
            if source.exists() and read(source) != result:
                raise ValueError(f'Chart diverges from {source}')
        save(output / name, result)
        counts = g._summary_grid(result['lattice'])
        return [d, counts['valid'], counts['roots']]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(record, diameters):
            print(*result, flush=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--diameters', nargs='+', type=float)
    args = parser.parse_args(argv)
    chart = Chart(args.study)
    write_charts(chart, args.output, args.diameters or range(50, 251), args.workers)


if __name__ == '__main__':
    main()
