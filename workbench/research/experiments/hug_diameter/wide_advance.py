"""Separate the early housing clearance from the later axial unloading.

The higher fixed roll axis and the planted axis differ by about 24 mm.
At D215 the width=5 grip hit the housing at t838 on the lower axis.
Temporarily lead the supporting bends at the start of the turn. Return
to the unaltered angle mapping before the supported hold. The transient
is applied to the *commands*, never to the cylinder or body state.
"""
import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_seated import seated


def advance(d, q, xy, *, width, extra, relief, lead, delay=0, when=858):
    path, offset = seated(d, q, xy, width=width, extra=extra, relief=relief, when=when)
    ticks = TICKS + lead*(_ramp(TICKS, 775, 828)-_ramp(TICKS, 850, 910))
    # Keep q4 locked to its calibrated proximal aperture while advancing.
    for j in (2, 3):
        path[:, j] = np.interp(ticks, TICKS, path[:, j])
    if delay:
        phase = TICKS - delay*(_ramp(TICKS, 824, 870)-_ramp(TICKS, 916, 990))
        path[:, 1] = np.interp(phase, TICKS, path[:, 1])
    return validate(path), offset


def study(d, a, b, k, w, q, sol):
    paths = {}
    for width, extra in ((5., 13.), (3.5, 13.), (1., 11.5), (2., 12.)):
        for lead, delay in ((6, 0), (12, 0), (-6, 0), (6, 6)):
            for relief in (1., 1.4, 1.65):
                name = f'a_{width:g}_{extra:g}_{lead}_{delay}_{relief:g}'
                paths[name] = advance(d, q, sol['xy_mm'], width=width, extra=extra,
                                      relief=relief, lead=lead, delay=delay)[0]
    return paths


def late(d, a, b, k, w, q, sol):
    """Isolate slip distance from the initial passage over the housing.

    Delay both bends in the load transfer (as in a_1_11.5_-6) but unload
    later in the roll to reduce the fixed body's overshoot. D210's ending
    angle passes at t875 with 1.6 deg, at t858 it slips too far.
    """
    paths = {}
    for lead, extra in ((-6, 11.5), (-12, 11.5), (-16, 11.5), (-6, 11.), (-12, 12.)):
        for when in (867, 875, 883):
            for relief in (1.3, 1.45, 1.6):
                key = f'late_{lead}_{extra:g}_{when}_{relief:g}'
                paths[key] = advance(d, q, sol['xy_mm'], width=1., extra=extra,
                                     lead=lead, relief=relief, when=when)[0]
    return paths


def rim(d, a, b, k, w, q, sol):
    """Check the second pressure transfer on the whole triangle.

    The most distant point of phase2-215 kept its fixed support, but tipped
    off the negative axial edge when planted. Compare a small reduction of
    the aperture delay and a slightly deeper release while preserving the
    width, which was critical at first contact near tick 838.
    """
    paths = {}
    for lead, extra, when, relief in ((-16, 11.5, 875, 1.60),
                                      (-16, 11.5, 875, 1.63),
                                      (-16, 11.5, 875, 1.66),
                                      (-16, 11.5, 875, 1.70),
                                      (-16, 11.5, 872, 1.60),
                                      (-16, 11.5, 877, 1.65),
                                      (-12, 11.5, 875, 1.45),
                                      (-12, 12.0, 883, 1.60),
                                      (-6, 11., 875, 1.60)):
        key = f'rim_{lead}_{extra:g}_{when}_{relief:g}'
        paths[key] = advance(d, q, sol['xy_mm'], width=1., extra=extra, lead=lead,
                             relief=relief, when=when)[0]
    return paths


def join(d,a,b,k,w,q,sol):
    """At D213 the D215 pressure window leaves the lower body unsupported.

    Test the pressure and delay of either neighbouring solution, with and
    without interpolating the lateral approach. The roll clock stays fixed.
    """
    from .wide_lift_wrap import pregrip
    xy=sol['xy_mm']
    far=xy[1]>pregrip(d,-25.,8.)['linear_reference_solver_y_mm']+9.
    out={}
    for family,f in [('short',1.),('ease',np.clip((d-210.)/5.,0.,1.)),('long',0.)]:
        width=5.-4.*f
        lead=(-6 if far else -16)*f
        extra=15.-(4. if far else 3.5)*f
        for release in (1.50,1.60,1.7,1.8):
            name=f'{family}_{release:g}'
            try:
                out[name]=advance(d,q,xy,width=width,lead=lead,extra=extra,
                                  when=875,relief=release)[0]
            except ValueError as exc:
                out[name]=str(exc)
    return out


def unload(d,a,b,k,w,q,sol):
    """D216/217: first hit before the t875 release in the fixed scene.

    Move the tangent radially inward to leave housing clearance during
    roll. Then cut the relief as diameter grows to avoid overshooting
    the fixed-body support after t1000. Test both planted and fixed.
    """
    out={}
    for width,extra,lead in [(1.,11.5,-16),(0.,11.,-16),(-1.5,11.,-16),(-2.,10.5,-10)]:
        for relief in (1.25,1.35,1.45,1.55):
            key=f'early_{width:g}_{extra:g}_{lead}_{relief:g}'
            try:
                out[key]=advance(d,q,sol['xy_mm'],width=width,lead=lead,
                                 extra=extra,when=875,relief=relief)[0]
            except ValueError as exc:
                out[key]=str(exc)
    return out


def crossover(d,a,b,k,w,q,sol):
    """Test the narrow intersection between two opposite axial failures.

    Planted drops at relief 1.35 and fixed overshoots at 1.55. Keep
    width 1 to preserve the first contact, change the phase near 1.45.
    """
    return {f'cross_{t}_{rel:g}':advance(d,q,sol['xy_mm'],width=1.,extra=11.5,lead=-16,
                                        when=t,relief=rel)[0]
            for t in (873,875,877) for rel in (1.45,1.47,1.49,1.51)}
