"""Bracket the axial overshoot between an undelayed and a delayed lift.

The planted D220 replay passed most often with the smallest roll delay
and strongest clamp tested. At the same setting the fixed replay tipped
past the opposite edge. Keep the 8° pause, shorten the downhill window
and increase jaw load. Compare the original and common approach points.
"""
from .wide_cross import upright
from .wide_lift_glide import finish, glide


# Geometry-only point 45 of the two development lattices. Limiting this
# probe to these diameters avoids extrapolating a geometric endpoint.
ENDPOINTS = {
    220: ([-60.75, -113.78773269248008], [-163.4989528706251, 174.1253830441893]),
    225: ([-57.5, -113.76116357266903], [-165.00660662855492, 176.26251372732287]),
}


def study(d, a, b, k, w, q, sol):
    if d not in ENDPOINTS:
        raise ValueError('Transition study requires D220 or D225')
    reference, center = ENDPOINTS[d]
    target = dict(q_deg=reference, solutions=[dict(xy_mm=center)])
    out = {}
    for name, lock in [('aim', False), ('common', True)]:
        start = upright(d, q, sol['xy_mm'], target, lock=lock)
        pause = finish(d, start, 'pause')
        for delay in (20, 23, 26, 29, 32):
            for relief in (-.60, -.80, -1., -1.25, -1.50):
                key = f'transition_{name}_{delay}_{relief:g}'
                out[key] = glide(pause, delay, relief)
    return out


def standing(d,a,b,k,w,q,sol):
    """Separate standing-only comparison, never a substitute for paired passes."""
    reference,center=ENDPOINTS[d]
    target=dict(q_deg=reference,solutions=[dict(xy_mm=center)])
    start=upright(d,q,sol['xy_mm'],target)
    return {'standing':glide(finish(d,start,'pause'),29,-.6)}
