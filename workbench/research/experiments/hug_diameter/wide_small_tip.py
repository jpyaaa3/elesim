"""Approach the outer corner of the left claw with a controlled roll lead.

The propped arm is rotated while retracted as in wide_small_guard. Around
closure, choose q3 and roll from a projected corner and proximal-face fit.
This uses only the nominal centre and diameter supplied to the policy.
"""
import numpy as np
from scipy.optimize import least_squares

from .blend import validate
from .wide_small import _closing_tick
from .wide_small_guard import _guarded, slowed


def _residual(angles, centre, radius, unit):
    """Three signed residuals in mm. Axes are lateral and forward from node0."""
    q3, q4, tilt = np.deg2rad(angles)
    x, y = centre
    theta = np.cumsum(np.repeat([q3/5, q4/5], 5))
    # End of node9, then the finite tip on the inner edge of the left jaw.
    c, s = np.cos(theta), np.sin(theta)
    tip = np.array([-50*s.sum() + 35.46*c[-1] - 89*s[-1],
                     50*c.sum() + 35.46*s[-1] + 89*c[-1]])
    # At -90 degrees the arm plane is horizontal. The outer tip is
    # 46.87 mm to one side of the plane, the opposite shank edge is 44 mm.
    tip[0] = tip[0]*np.cos(tilt) - 46.87*np.sin(tilt)
    radial = (x - 44*np.sin(tilt))/np.cos(tilt)
    k = -25/np.tan(q3/10)
    gap = k - 35 - radius - np.hypot(k - radial, y + 25)
    return np.r_[tip - centre - unit*radius, gap]


def fit(xy_mm, diameter_mm, direction_deg=40.):
    """Approximate the desired jaw corner at simultaneous first contact."""
    x, y = xy_mm
    centre = np.array([-x, y - 144.5])
    angle = np.deg2rad(direction_deg)
    unit = np.array([np.cos(angle), -np.sin(angle)])
    # The cone can join this interval without violating either bend rate.
    result = least_squares(_residual, (-57., -176., 5.),
                           bounds=([-76., -179.95, 0.], [-36., -163., 30.]),
                           args=(centre, diameter_mm/2, unit))
    if not result.success:
        raise ValueError('Corner projection did not converge')
    return result.x, result.fun


def _timing(slow, angles):
    q3, q4, beta = angles
    tick = _closing_tick(slow, q4)
    # A little overtravel to allow for the discrete proximal faces.
    # Invert the cubic roll profile at this q4 crossing.
    p = (beta + 1.5)/90.
    u = .5 - np.sin(np.arcsin(1. - 2.*p)/3.)
    hit = _closing_tick(slow, -180.)
    return float(q3 - 1.), float(hit + 80 - tick + 265*u)


def study(d, a, b, k, w, q, sol):
    if not 50 <= d <= 65:
        raise ValueError('Corner acquisition study requires D50–65')
    slow = slowed(validate(a))
    hit = _closing_tick(slow, -180.)
    # The front corner met the D50 cylinder near a 40° bearing in the
    # successful lean controls. Separate proximal adjustment from roll lead.
    initial, lead = _timing(slow, fit(sol['xy_mm'], d)[0])
    shallow, early = _timing(slow, fit(sol['xy_mm'], d, 25.)[0])
    return dict(corner_bend=_guarded(slow, hit, initial=initial, lean=135, carry=0.),
                corner_lead=_guarded(slow, hit, lean=lead, carry=0.),
                corner_fit=_guarded(slow, hit, initial=initial, lean=lead, carry=0.),
                corner_shallow=_guarded(slow, hit, initial=shallow, lean=early, carry=0.))
