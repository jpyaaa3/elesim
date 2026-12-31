"""Relate D60 roll and extension timing to the transition off the jaw tip."""
import numpy as np

from .wide_small import STOP_DIAMETER
from .wide_small_edge import edge
from .wide_small_pivot import pivot
from .wide_small_scoop import intercept


def side_bend(d, s=89.):
    """Positive magnitude of the proximal bend at s+ on the q4 stop."""
    if not 50 <= d < 62.5:
        raise ValueError('Expected a retracted tip approach')
    delta = STOP_DIAMETER - d
    a = .5 * (delta + (s + 25.)**2 / delta)
    return float(np.rad2deg(10.*np.arctan(25. / (a + 35. + d/2.))))


def clock_fraction(d, y, bearing=4.):
    """Keep the full extension time while q3 is at the shallow slew limit."""
    bend = -intercept(y, d, bearing)
    return float(np.clip((bend - 33.) / (side_bend(d) - 33.), 0., 1.))


def study(d, a, b, k, w, q, sol):
    from .wide_small_refined import _quicker_extension

    if d != 60:
        raise ValueError('Expected D60')
    y = sol['xy_mm'][1]
    path = edge(d, a, y)
    # Isolate the effect of the clock by changing only the bearing used
    # to estimate the bend. The last arm keeps the original clock and
    # shortens the roll transition between the 45 degree wedge approach
    # and a 75 mm side contact.
    bend = -intercept(y, d, 12.)
    lead = float(np.interp(bend, [45., side_bend(d, 75.)], [12., 30.]))
    return dict(jaw_clock=_quicker_extension(path, clock_fraction(d, y)),
                reference_clock=_quicker_extension(path, clock_fraction(d, y, 12.)),
                side_roll=pivot(d, a, y, gain=0., advance=lead, load=-78.))


def batch60(sources, root):
    """Generate all three development arms and XY probes for jaw_clock."""
    from .library import command_hash
    from .wide_design import DIRECTIONS, PROBES, RADII, place, write
    from .wide_geometry import digest, read

    chart = root/'geometry'/'lattice-60.json'

    def cases():
        for pt in read(chart)['lattice']:
            sol, w, q = pt['solutions'][0], pt['weights'], pt['q_deg']
            paths = study(60, *sources.commands(w), sources.kernel, w, q, sol)
            for method, path in paths.items():
                row = dict(sol, method=method, family=method, rank=0, point=pt['point'], weights=w,
                           q_deg=q, estimated_diameter_mm=60, measured_xy_mm=sol['xy_mm'],
                           commands_sha256=command_hash(path))
                yield place(row, 60, 0, 0, 'development'), path
                if method == 'jaw_clock' and pt['point'] in PROBES:
                    for radius in RADII:
                        for angle in DIRECTIONS:
                            yield place(row, 60, radius, angle, 'tolerance'), path
    write(root, 'improve-60', 60, cases(), chart_sha256=digest(chart))
