"""Convex interpolation of aligned, padded four-axis command trajectories.

q3/q4 are total degrees. Commands are metres, bounded roll radians and two
per-node bend radians. All three angular axes are position limited, so a
periodic angle unwrap would change the intended path.
"""
import numpy as np

from ..hug_c.triangle import weights
from .geometry import MANIFEST


TICKS = np.arange(round(MANIFEST['episode_s'] / MANIFEST['dt_s']) + 1, dtype=float)
METHODS = ('same_q', 'd100', 'nearest', 'chart', 'phase', 'steady', 'square', 'brace')


def _array(value, shape, name):
    data = np.asarray(value)
    if data.shape != shape or data.dtype.kind not in 'ifu' or not np.isfinite(data).all():
        raise ValueError(f'Expected finite {name} of shape {shape}')
    return data.astype(float, copy=False)


def validate(commands):
    """Check the replay admission limits without clipping or rate limiting."""
    from elesim_protocol.hug_linear import TRAVEL_BUDGET_M

    path = _array(commands, (len(TICKS), 4), 'commands')
    if not np.allclose(path[0], MANIFEST['home'], atol=1e-7, rtol=0):
        raise ValueError('Commands must start at Home')
    if (np.any(path < np.asarray(MANIFEST['lower']) - 1e-7)
            or np.any(path > np.asarray(MANIFEST['upper']) + 1e-7)):
        raise ValueError('Command outside joint position limits')
    step = abs(np.diff(path, axis=0))
    slew = np.asarray(MANIFEST['required_physics']['command_slew_per_s']) * MANIFEST['dt_s']
    if np.any(step > np.minimum(slew, MANIFEST['max_step']) + 1e-7):
        raise ValueError('Command exceeds slew limit')
    if step[:, 0].sum() > TRAVEL_BUDGET_M + 1e-9:
        raise ValueError('Command exceeds cumulative linear travel')
    return path


def _inside(vertices, q, domain):
    w = weights(vertices, q)
    if not np.isfinite(w).all() or w.min() < -1e-9 or w.max() > 1 + 1e-9:
        raise ValueError(f'outside_{domain}_triangle')
    # The XY inverse can leave ~3e-11 degree residue at a known vertex.
    # Snap only the vertex itself; preserve all interior and edge weights.
    vertex = np.max(abs(np.asarray(vertices)-q),axis=1) < 1e-10
    if vertex.sum()==1:
        return vertex.astype(float)
    # Match the inverse solver's tolerance at the boundary. Original vertex
    # commands must survive even when the linear solve leaves a small residue.
    w[w < 1e-12] = 0.
    return w / w.sum()


def _events(bank):
    e = np.asarray(bank.get('events'))
    if (e.ndim != 1 or len(e) < 2 or e.dtype.kind not in 'ifu' or not np.isfinite(e).all()
            or e[0] != 0 or e[-1] != TICKS[-1] or np.any(np.diff(e.astype(float)) < 0)):
        raise ValueError('invalid_event_knots')
    return e.astype(float, copy=False)


def _phase(paths, lo, hi, alpha):
    """Use the weighted event times without quantizing intermediate knots.

    Within an interval, (1-a) dt_lo/dt + a dt_hi/dt = 1. Thus any common
    per-axis speed bound survives the time change and convex blend, even
    across adjacent intervals. A repeated source time simply holds position.
    """
    if alpha == 0 or alpha == 1:
        return paths, _events(lo if alpha == 0 else hi)
    start, end = _events(lo), _events(hi)
    if start.shape != end.shape:
        raise ValueError('incompatible_event_knots')
    target = (1 - alpha) * start + alpha * end
    target[-1] = TICKS[-1]
    # Co-located events in both inputs describe one interpolation boundary.
    keep = np.r_[True, (np.diff(start) > 0) | (np.diff(end) > 0)]
    if np.any(np.diff(target[keep]) <= 0):
        raise ValueError('incompatible_event_knots')
    warped = []
    for path, events in zip(paths, (start, end), strict=True):
        ticks = np.interp(TICKS, target[keep], events[keep])
        warped.append(np.column_stack([np.interp(ticks, TICKS, axis) for axis in path.T]))
    return warped, target


def stabilize(path, knots, alpha, *, axes=(1, 2)):
    """Suppress residual movement in the hold without changing either endpoint.

    Anchor a constant reference 200 ms past the measured hold milestone.
    The factor is the elementary quadratic bubble on a unit interval.
    No future physical measurements or test labels are used. Both the constant
    and original command have the same value at the transition, so axis rates
    can only decrease. Fractional ticks are evaluated on the source polyline.
    """
    if not 0 <= alpha <= 1 or len(knots) < 3:
        raise ValueError('Invalid stabilization interval')
    result = path.copy()
    if alpha == 0 or alpha == 1:
        return result
    start = float(knots[-2]) + .20 / MANIFEST['dt_s']
    fraction = 4 * alpha * (1-alpha)
    for axis in axes:
        v = path[:,axis]
        frozen = np.interp(start,TICKS,v)
        result[TICKS>start,axis] += fraction * (frozen - v[TICKS>start])
    return result


def square_contact(path, knots, alpha):
    """Align the plane of the arm with an upright object around two-sided contact.

    The earlier actor starts lifting before the distal face has settled.
    Intersect with a cone whose slopes are the physical roll slew. Taking
    the pointwise minimum of two rate-limited signals keeps that rate bound.
    Only the interior of a trained diameter interval is affected.
    """
    out = path.copy()
    if alpha in (0, 1):
        return out
    if not 0 < alpha < 1 or len(knots) != 6:
        raise ValueError('Need measured two-contact and grasp milestones')
    slope = min(MANIFEST['max_step'][1],
                MANIFEST['dt_s']*MANIFEST['required_physics']['command_slew_per_s'][1])
    t0 = knots[1]
    t1 = min(t0+.2/MANIFEST['dt_s'],knots[3])
    cap = MANIFEST['lower'][1]+slope*np.maximum(0.,np.maximum(t0-TICKS,TICKS-t1))
    out[:,1] += 4*alpha*(1-alpha)*np.minimum(cap-path[:,1],0.)
    return out


def adjust(path, knots, alpha, q3=0., q4=0.):
    """Smooth load adjustment during roll. Exact source trajectory at either anchor."""
    if alpha in (0,1):
        return path.copy()
    if not 0 < alpha < 1 or len(knots) != 6 or not knots[3] < knots[4]:
        raise ValueError('Need an interior lift interval')
    h = np.clip((TICKS-knots[3])/(knots[4]-knots[3]),0.,1.)
    result=path.copy()
    result[:,2:] += (h*h*(3.-2.*h)*4.*alpha*(1.-alpha))[:,None]*np.deg2rad([q3,q4])/5
    return validate(result)


def blend(method, q_deg, diameter_mm, lo, hi, vertices):
    """Return commands and their provenance. The caller validates the final path.

    The chart methods require an externally established vertex correspondence.
    same_q instead evaluates q in each contributing bank independently. At a
    training diameter only its own support is relevant. refs and weights have
    six entries, in lower-then-upper case order. An unused bank has zero weights.
    """
    if method not in METHODS:
        raise ValueError('unknown_blend_method')
    lower, d, upper = _array([lo['diameter_mm'], diameter_mm, hi['diameter_mm']], (3,), 'diameters')
    if not 0 < lower < upper or not lower <= d <= upper:
        raise ValueError('outside_diameter_interval')
    alpha = float((d - lower) / (upper - lower))
    fraction = {'d100': 0., 'nearest': float(alpha > .5)}.get(method, alpha)
    q = _array(q_deg, (2,), 'q_deg')
    if method == 'same_q':
        wl = _inside(lo['vertices'], q, 'lower') if fraction < 1 else np.zeros(3)
        wh = _inside(hi['vertices'], q, 'upper') if fraction > 0 else np.zeros(3)
    else:
        if d == lower or d == upper:
            vertices = (lo if d == lower else hi)['vertices']
        w = _inside(vertices, q, 'chart')
        wl = w if fraction < 1 else np.zeros(3)
        wh = w if fraction > 0 else np.zeros(3)

    paths, refs = [], []
    for bank, local in ((lo, wl), (hi, wh)):
        ids = bank['case_ids']
        if len(ids) != 3 or not all(isinstance(i, str) and i for i in ids):
            raise ValueError('invalid_case_ids')
        refs.extend(ids)
        values = _array(bank['paths'], (3, len(TICKS), 4), 'bank paths')
        paths.append(np.tensordot(local, values, axes=1))
    info = dict(method=method, alpha=alpha, upper_fraction=fraction, refs=refs,
                lower_weights=wl.tolist(), upper_weights=wh.tolist(),
                weights=np.r_[(1 - fraction) * wl, fraction * wh].tolist())
    if method in ('phase','steady','square','brace'):
        paths, knots = _phase(paths, lo, hi, alpha)
        info['phase_knots'] = knots.tolist()
    result = (1 - fraction) * paths[0] + fraction * paths[1]
    if method == 'steady':
        result = stabilize(result,knots,alpha)
        info['hold_motion_removed_fraction'] = 4 * alpha * (1-alpha)
    if method == 'square':
        result = square_contact(result,knots,alpha)
        info['roll_alignment_fraction'] = 4 * alpha * (1-alpha)
    if method == 'brace':
        result = adjust(result,knots,alpha,q3=-6.)
        info['q3_lift_delta_deg'] = -6.*4.*alpha*(1.-alpha)
    return result, info
