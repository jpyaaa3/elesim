"""Short axial centring during the loaded roll at D175–185.

The free-body D175 trace held the cylinder centre about 60 mm off the
arm plane until distal pressure decayed. The support half-width is only
44 mm. A short reduction in squeeze permits gravity to centre the load
before the roll is horizontal. Compare the duration and timing of a
deliberate opening, including openings past the onset of axial motion.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_wrap import pregrip
from .wide_seated import seated


def opening(source, amount, peak, dwell):
    """Use total degrees and command ticks. Keep the final seat unchanged."""
    path = source.copy()
    end = peak + dwell
    phase = _ramp(TICKS, peak-16, peak) - _ramp(TICKS, end, end+14)
    path[:, 3] += np.deg2rad(amount * phase) / 5.
    return validate(path)


def study(d, a, b, k, w, q, sol):
    """Use only estimated diameter and depth for both body conditions."""
    if not 175. <= d <= 185.:
        raise ValueError('Outside the short-opening comparison')
    result = {}
    for side, extra, levels in [(57., 13., [2.35, 1.9, 1.6]),
                                (61.5, 15., [4.5, 3.55, 2.7])]:
        aim = (-.5*d-side, sol['xy_mm'][1])
        base, _ = seated(d, q, aim, width=0., extra=extra, relief=0.)
        threshold = np.interp(d, [175., 180., 185.], levels)
        for peak in (907, 916):
            for dwell in (4, 11, 18):
                for margin in (.35, 1.1, 1.85):
                    name = f'window_{side:g}_{peak}_{dwell}_{margin:g}'
                    result[name] = opening(base, threshold+margin, peak, dwell)
    return result


def pocket(d, q, xy, side):
    """Aim at R+side laterally at the end of the +6° paddle.

    Invert the lateral maximum in wide_nudge.paddled after the depth
    cap in wide_coast.arc. This keeps the commanded pocket independent
    of whether the swept corner touched the upright cylinder.
    """
    reference = pregrip(d, -25., 8.)['linear_reference_solver_y_mm']
    y = min(xy[1], reference - 6.)
    guard = np.hypot(35., 44.) + (.5-max(50., y-119.5)/150.)*1.5
    bias = side - max(-xy[0] - d/2., guard)
    base, _ = seated(d, q, xy, width=bias, extra=13., relief=0.)
    return base


def settle(source, amount, fraction=0.):
    """Shorten the opening as the release amplitude increases."""
    path = source.copy()
    catch = 938. - 13.*fraction
    duration = 57. - 35.*fraction
    phase = _ramp(TICKS, 858, 903) - _ramp(TICKS, catch, catch+duration)
    path[:, 3] += np.deg2rad(amount * phase) / 5.
    return validate(path)


def reach(d, y):
    """Additional opening for objects beyond the available slide travel."""
    reference = pregrip(d, -25., 8.)['linear_reference_solver_y_mm']
    return 1. - np.exp(-max(0., y-reference-2.)/15.)


def lateral(d, a, b, k, w, q, sol):
    """Near −35° and −40° capture branches with one overreach control."""
    if not 175. <= d <= 185.:
        raise ValueError('Outside the fixed lateral comparison')
    xy = sol['xy_mm']
    pivot = float(np.interp(d, [175., 180., 185.], [1.75, 1.7, 1.65]))
    result = {}
    for side in (52., 54.):
        base = pocket(d, q, xy, side)
        for delta in (-.2, 0., .2):
            result[f'pocket_{side:g}_{delta:g}'] = settle(base, pivot+delta)
        result[f'pocket_{side:g}_short'] = settle(base, pivot+.2, 1.)
    base = pocket(d, q, xy, 56.2)
    result['pocket_56_0'] = settle(base, pivot)
    fraction = reach(d, xy[1])
    amplitude = float(np.interp(d, [175., 180., 185.], [2.15, 1.25, 1.]))
    result['pocket_56_reach'] = settle(base, pivot+amplitude*fraction, fraction)
    return result


def slope_side(d, y, angle):
    """Compensate the paddle's radial slope after slide travel is exhausted.

    The slide reaches its forward stop at y_ref−6. The subsequent depth
    excess projects onto a face inclined by angle from the straight arm.
    Keep lateral aim inside the same −35° loaded continuation branch.
    """
    if not 172.5 <= d < 188. or not 0. <= angle <= 6.:
        raise ValueError('Outside the projected paddle comparison')
    stop = pregrip(d, -25., 8.)['linear_reference_solver_y_mm'] - 6.
    excess = max(0., y-stop)
    return max(51., 54. - np.tan(np.deg2rad(angle))*excess)


def projected(d, q, xy, angle, delta=0.):
    """Single candidate for both body modes. Angle zero is the 54 mm control."""
    base = pocket(d, q, xy, slope_side(d, xy[1], angle))
    pivot = float(np.interp(d, [175., 180., 185.], [1.75, 1.7, 1.65]))
    return settle(base, pivot+delta)


def slope(d, a, b, k, w, q, sol):
    """Three paddle projections and three release levels over all 45 points."""
    # At sweep the +6° total proximal bend is shared by five joints.
    # Compare the second and third faces with the full bend as an upper bound.
    return {f'slope_{angle:g}_{delta:g}': projected(d, q, sol['xy_mm'], angle, delta)
            for angle in (2.4, 3.6, 6.) for delta in (-.1, 0., .1)}


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    from .wide_trials import Sources, generate

    parser = argparse.ArgumentParser(description='Prepare fixed or projected lateral aims')
    parser.add_argument('prior', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('tag', choices=['slope', 'pocket'])
    parser.add_argument('diameters', type=float, nargs='+')
    args = parser.parse_args()
    sources = Sources(args.prior)
    for diameter in args.diameters:
        generate(sources, args.root, diameter, args.tag, slope if args.tag == 'slope' else lateral)
