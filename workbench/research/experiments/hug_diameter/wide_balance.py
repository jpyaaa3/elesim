"""Change the closing preload *after* clearance, separately from acquisition."""
from functools import lru_cache
import numpy as np
from . import geometry
from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift import candidates as lifts


@lru_cache(maxsize=128)
def edges(d, kernel):
    bends = np.arange(-88., -4.)
    ranges = geometry._run('fibers', d, kernel, step=.1, points=bends.tolist())
    return {a: r[0][0] for a,r in zip(bends,ranges) if len(r)==1}


def relax(path, terminal, start=832, end=1020):
    """Move to a specified point of the static contact locus while unloading."""
    shift = np.deg2rad(terminal)/5 - path[-1,2:]
    result = path.copy()
    result[:,2:] += _ramp(TICKS, start, end)[:, None]*shift
    return validate(result)


def study(d,a,b,k,w,q,sol):
    base = lifts(d,b,k,w,q)['push_slide']
    support = edges(d,k)
    bends = sorted(set(min(support, key=lambda x:abs(x-v)) for v in (-60,-49,-36,-25,-18,-10)))
    out = {}
    for angle in bends:
        for bias in (-6,-3,0,2,4,6,9):
            # Larger bias means more commanded squeeze at constant q3.
            key = f'load_{-angle:g}_{bias}'
            try:
                out[key] = relax(base,(angle,support[angle]-bias))
            except ValueError as exc:
                out[key] = str(exc)
    return out
