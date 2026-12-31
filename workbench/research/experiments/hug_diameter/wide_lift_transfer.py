"""Complete the change of support with the cylinder still on the floor.

In the wide trial, initial roll produced plate contacts before the cylinder
tilted. Here the slide and proximal opening move while the arm stays at
roll -90 degrees. Only after the commanded motion to a shallower pregrip
has finished do the roll and the gravity-dependent load change start.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_acquire import approach, tangent
from .wide_lift_roll import continuation
from .wide_lift_wrap import pregrip


def transfer(d, q, xy, *, reach=-25., before=-10., pressure=9., release=0.):
    """Use a 9 N acquisition and vary the intended just-before-roll load.

    reach selects the initial slide retraction from an ideal wrap at that
    bend. before sets the desired proximal bend before lifting. release in
    total degrees lets the distal claw open a little near mid-transfer to
    reduce the initial inward shove while preserving both end commands.
    """
    if not -25. <= before <= -5. or not 0 <= release <= 3.:
        raise ValueError('Invalid pre-lift transfer')
    target_y = pregrip(d, reach, 8.)['linear_reference_solver_y_mm']
    stroke = float(np.clip(target_y-xy[1], 0., 55.))
    first = tangent(d, tuple(q), tuple(xy), stroke, 0.)
    loaded = tangent(d, tuple(q), tuple(xy), stroke, 9.)
    path = approach(first, loaded)
    angles, bends, _ = continuation(d, before, -5., pressure, .15, 65.)
    # 55 mm over 135 ticks leaves margin under the calibrated linear slew.
    blend = _ramp(TICKS, 765, 900)
    path[:,0] += stroke/1000.*blend
    path[:,2:] += blend[:, None]*(np.deg2rad(bends[0])/5.-path[-1,2:])
    path[:,3] += np.deg2rad(release)/5.*4.*blend*(1.-blend)
    progress = 90.*_ramp(TICKS[915:], 915, 1150)
    path[915:,1] = np.deg2rad(progress-90.)
    for i in range(2):
        path[915:,2+i] = np.deg2rad(np.interp(progress, angles, bends[:,i]))/5.
    return validate(path)


def study(d, a, b, k, w, q, sol):
    out = {}
    for reach in [-25., -10.]:
        for before in [-15., -5.]:
            for release in [0., 1.2]:
                key = f'floor_{-reach:g}_{-before:g}_{release:g}'
                try:
                    out[key] = transfer(d, q, sol['xy_mm'], reach=reach, before=before, release=release)
                except ValueError as exc:
                    out[key] = str(exc)
    return out
