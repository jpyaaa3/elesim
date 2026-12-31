"""Short distal pressure transient at the start of loaded roll.

The first few degrees move the proximal and distal contacts onto opposite
axial edges. The measured upright load decays during this switch. Compare
extra distal travel around the switch, with or without a coordinated early
proximal opening and with two amounts of available forward travel.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_acquire import approach, tangent
from .wide_lift_roll import continuation
from .wide_lift_wrap import pregrip


def pulse(d, q, xy, extra_deg, onset, opening, extra_stroke):
    """Perturb the lift without changing either Home or the loaded seat.

    The surge is specified in total command degrees. No particular force is
    guaranteed. Use only the nominal xy, diameter and chosen inverse pose.
    """
    if not 0 <= extra_deg <= 15 or not -20 <= onset <= 10 or not 0 <= opening <= 10:
        raise ValueError('Outside contact-switch study')
    target = pregrip(d, -25., 8.)['linear_reference_solver_y_mm']
    stroke = float(np.clip(target-xy[1]+extra_stroke, 0., 55.))
    first, loaded = (tangent(d, tuple(q), tuple(xy), stroke, f) for f in (0., 9.))
    result = approach(first, loaded)
    start = 765
    initial = loaded['q_command_deg']
    branch = float(np.clip(5.*round(initial[0]/5.), -40., -15.))
    grid, targets, _ = continuation(d, branch, -5., 9., .15, 65.)
    offset = np.subtract(initial, targets[0])
    targets = targets + (1.-_ramp(grid, 0., 40.))[:, None]*offset
    progress = 90.*_ramp(TICKS[start:], start, start+235)
    result[start:,1] = np.deg2rad(progress-90.)
    for i in range(2):
        result[start:,i+2] = np.deg2rad(np.interp(progress, grid, targets[:,i]))/5.
    # Start the remaining slide as the distal squeeze rises. Retain velocity
    # headroom during the trapezoid and keep total travel at 120 mm.
    travel = max(50, int(np.ceil(stroke/.42)))
    result[:,0] += stroke/1000.*_ramp(TICKS, start-10, start-10+travel)
    advance = _ramp(TICKS, start+onset, start+onset+30)
    pulse_shape = advance-_ramp(TICKS, start+60, start+155)
    # Track the change in unloaded reach when the proximal bend opens.
    # Estimate dq4/dq3 from two independent loaded tangent solutions.
    lo = pregrip(d, -25., 9.)['q_command_deg'][1]
    hi = pregrip(d, -15., 9.)['q_command_deg'][1]
    result[:,2] += np.deg2rad(opening)/5.*pulse_shape
    result[:,3] += np.deg2rad(opening*(hi-lo)/10.-extra_deg)/5.*pulse_shape
    return validate(result)


def study(d, a, b, k, w, q, sol):
    out = {}
    for extra in (3., 6., 9., 12.):
        for onset in (-10, 5):
            for opening in (0., 7.):
                for stroke in (0., 20.):
                    key = f'pulse_{extra:g}_{onset}_{opening:g}_{stroke:g}'
                    try:
                        out[key] = pulse(d, q, sol['xy_mm'], extra, onset, opening, stroke)
                    except ValueError as exc:
                        out[key] = str(exc)
    return out
