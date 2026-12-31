"""Reserve time for seating without moving the jaw into the mounting wedge."""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp as trapezoid
from .wide_small import _closing_tick, _ramp
from .wide_small_clock import _clock
from .wide_small_pivot import pivot
from .wide_small_scoop import intercept


def _extension(path):
    # Extension in the retracted approach occupies 340 ticks before the
    # high-curvature closure. Reserve 50 of them for the terminal hold.
    end, save = 805, 50
    motion = _clock(path[465:end+1], end-465-save)
    return validate(np.vstack((path[:465], motion[:-1], path[end:],
                               np.repeat(path[-1:], save, axis=0))))


def edge(d, a, y, *, clear=False, fast=False, ease=False, load=-78.):
    bend = -min(-33., intercept(y, d, 12.))
    # Keep 12 ticks of advance on the shallow approach where the
    # proximal angle saturates. Deeper bends require up to 30 ticks.
    # Test delaying the extra advance until the jaw passes the wedge.
    start = 45. if clear else 42.
    advance = float(np.interp(bend, [start, 51.], [12., 30.]))
    path = pivot(d, a, y, gain=0., advance=advance, load=load)
    if ease:
        t = _closing_tick(path, -180.) + 65
        clock = np.interp(TICKS, [0., t, t+120., TICKS[-1]], [0., t, t+100., TICKS[-1]-20.])
        path[:, 1] = np.interp(clock, TICKS, path[:, 1])
        path = validate(path)
    return _extension(path) if fast else path


def shift(path, save=65., *, release=False):
    """Preserve D65 contact timing relative to the end of the opening."""
    out = path.copy()
    if release:
        # The original releases five degrees over 125 ticks. Complete
        # the same movement close to lift, to avoid drift during hold.
        out[912:, 2] = np.deg2rad(-76. + 5.*_ramp(912., 55.)[912:])/5.
    if save:
        t = TICKS + save*trapezoid(TICKS, 0., 200.-save)
        out = np.column_stack([np.interp(t, TICKS, axis) for axis in out.T])
    return validate(out)


def study(d, a, b, k, w, q, sol):
    if d == 65:
        from .wide_small_rule import rule
        control = rule(d, a, k, w, q, sol)[1]
        return dict(edge_shift=shift(control), edge_release=shift(control, 0., release=True),
                    edge_combined=shift(control, release=True))
    if d != 60:
        raise ValueError('Expected D60 or D65')
    args = (d, a, sol['xy_mm'][1])
    return dict(edge=edge(*args),
                edge_fast=edge(*args, fast=True),
                edge_ease=edge(*args, ease=True),
                edge_clear=edge(*args, clear=True),
                edge_clear_fast=edge(*args, clear=True, fast=True),
                edge_clear_ease=edge(*args, clear=True, ease=True),
                edge_press=edge(*args, load=-79.),
                edge_fast_ease=edge(*args, fast=True, ease=True))


def batch65(sources, root):
    """Compare three schedules and test XY-only offsets for the first one."""
    from .library import command_hash
    from .wide_design import DIRECTIONS, PROBES, RADII, place, write
    from .wide_geometry import digest, read

    chart = root/'geometry'/'lattice-65.json'

    def cases():
        for pt in read(chart)['lattice']:
            sol = pt['solutions'][0]
            w, q = pt['weights'], pt['q_deg']
            paths = study(65, *sources.commands(w), sources.kernel, w, q, sol)
            for method, path in paths.items():
                row = dict(sol, method=method, family=method, rank=0, point=pt['point'], weights=w,
                           q_deg=q, estimated_diameter_mm=65, measured_xy_mm=sol['xy_mm'],
                           commands_sha256=command_hash(path))
                yield place(row, 65, 0, 0, 'development'), path
                if method == 'edge_shift' and pt['point'] in PROBES:
                    for radius in RADII:
                        for angle in DIRECTIONS:
                            yield place(row, 65, radius, angle, 'tolerance'), path
    write(root, 'edge-65', 65, cases(), chart_sha256=digest(chart))
