"""Move the upright cylinder farther onto the claw before the loaded roll.

The command solves tangency for a laterally shifted center. A proximal lead
tests whether it is possible to realize this displacement before both sides
are loaded. A separate forward transfer uses part of the slide during initial
closure. Neither change modifies the initial object pose in simulation.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_acquire import tangent
from .wide_lift_pulse import pulse
from .wide_lift_wrap import pregrip


def reach(d, q, xy, *, offset, lead, transfer, extra):
    """Return an open-loop path in the same units and frame as pulse."""
    if not 0. <= offset <= 8. or not 0. <= transfer <= 20.:
        raise ValueError('Outside pre-roll displacement study')
    x, y = xy
    y0 = pregrip(d, -25., 8.)['linear_reference_solver_y_mm']
    stroke = float(np.clip(y0-y, 0., 55.-transfer))
    # The center and the hand advance together in the target geometry.
    # The relative X at initial closure equals that after the transfer.
    target = (x-offset, y+transfer)
    path = pulse(d, q, target, extra, -10, 0., stroke+target[1]-y0)
    path[:, 0] -= transfer/1000.*(_ramp(TICKS, 260, 555)-_ramp(TICKS, 690, 745))
    if lead:
        nominal = tangent(d, tuple(q), tuple(xy), stroke+transfer, 0.)
        # Stay above the original object during the approach. Close the
        # proximal side first, giving the object time to move outwards.
        start = nominal['q_command_deg'][0]+4.
        end = 5.*np.rad2deg(path[690, 2])
        proximal = 50.+(start-50.)*_ramp(TICKS, 465, 630)+(end-start)*_ramp(TICKS, 630, 660)
        path[465:691, 2] = np.deg2rad(proximal[465:691])/5.
    return validate(path)


def study(d, a, b, k, w, q, sol):
    out = {}
    for offset in (0., 4., 8.):
        for lead in (False, True):
            for transfer in (0., 20.):
                for extra in (9., 12.):
                    name = f'reach_{offset:g}_{int(lead)}_{transfer:g}_{extra:g}'
                    try:
                        out[name] = reach(d, q, sol['xy_mm'], offset=offset, lead=lead,
                                          transfer=transfer, extra=extra)
                    except ValueError as exc:
                        out[name] = str(exc)
    return out
