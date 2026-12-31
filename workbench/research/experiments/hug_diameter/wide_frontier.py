"""Large-diameter support transfer. No trial result is read during a query.

For upright transfers the chart's last vertex provides a *reference* that
is known before observing any motion. It is not the simulated position
after the object has been manipulated. A common target deliberately tests
whether multiple measured starts share a physical capture region.
"""
import numpy as np

from .wide_funnel import trajectory
from .wide_cross import upright
from .wide_relay import relay
from .wide_brake import decelerate


# Search individuals carry an approach, contact timing, pressure transient
# and landing posture, not a sampled command history.
POCKET = {
    240: (-9.92908,16.00192,13.2483,88.77915,140.16974,-10.85411,14.03161,17.56122,
          199.99205,-3.,.64082,-9.59302,-7.74434,.53113,52.40244,172.29124),
    245: (-9.88794,17.34869,13.,90.30952,141.44008,-10.54613,11.95047,21.30987,
          201.66013,-3.43366,.60157,-11.67187,-10.05995,.13802,52.63673,173.07981),
    250: (-6.22219,13.3033,25.94053,72.84352,190.79742,-6.18224,-3.94704,1.1929,
          222.97556,-7.68022,.08,-23.88403,-12.,-1.28446,49.35297,198.41905)
}
FIT = {240: ('fn0-240', 24), 245: ('fn0-245', 54), 250: ('fn1-250', 114)}


def fit_provenance(family, d, xy=None):
    """Development coefficient sources, separate from PPO reference weights."""
    if family == 'closure_pocket':
        if d < 240.:
            return [dict(batch='fn2-235', index=0, fraction=.75),
                    dict(batch='fn0-240', index=89, fraction=.25)]
        grid = sorted(POCKET)
        weights = np.array([np.interp(d,grid,unit) for unit in np.eye(len(grid))])
        return [dict(batch=FIT[diam][0], index=FIT[diam][1], fraction=float(weight))
                for diam, weight in zip(grid, weights, strict=True) if weight > 0.]
    if family=='upright_regrasp' and xy is not None and xy[1] < 190.:
        batch,index = ('fn0-235',49) if d < 232.5 else ('fn2-235',0)
        return [dict(batch=batch,index=index,stage='near pocket')]
    sources = [dict(batch='ce1-225', index=85, stage='upright transfer')]
    if family == 'upright_regrasp':
        sources.append(dict(batch='fn0-235', index=49, stage='regrasp'))
    return sources


def choose(d):
    if 217.5 <= d < 227.5:
        return 'upright_transfer'
    if 227.5 <= d < 237.5:
        return 'upright_regrasp'
    if 237.5 <= d <= 250:
        return 'closure_pocket'
    raise ValueError('Outside transfer range')


def configuration(family,d,xy=None):
    if family=='closure_pocket':
        if d < 240.:
            from .wide_escape import profile
            return dict(profile=profile(.25,24.,0.).tolist(),
                        derived_from='shared clearance arc', earlier_opening_ticks=24)
        grid=sorted(POCKET)
        knobs=[float(np.interp(d,grid,y)) for y in zip(*(POCKET[i] for i in grid),strict=True)]
        return dict(profile=knobs, derived_from='shared contact optimization')
    if family=='upright_transfer':
        return dict(profile=dict(lock=False,opening=.35), braking=None)
    if family=='upright_regrasp':
        if xy is not None and xy[1] < 190.:
            # Moving an already close barrel to the common grasp sweeps it
            # into the plate before contact settles (pass-235, t1036–38).
            from .wide_escape import NEAR
            from .wide_relay import REFERENCE
            return dict(profile=list(REFERENCE if d < 232.5 else NEAR),
                        approach='near pocket', braking=None)
        alpha=float(np.clip((d-230.)/5.,0.,1.))
        return dict(profile=dict(depth=189.+7.*alpha,side=46.+6.*alpha,reopen=1.),braking=None)
    raise ValueError('Unknown transfer strategy')


def solve(planner,family,d,q,xy):
    cfg=configuration(family,d,xy)
    if family=='closure_pocket' or cfg.get('approach')=='near pocket':
        return trajectory(d,q,cfg['profile'])
    target=planner.lattice(d)[-1]
    if family=='upright_transfer':
        source=upright(d,q,xy,target,**cfg['profile'])
    else:
        source=relay(d,q,xy,target['q_deg'],**cfg['profile'])
    if cfg['braking'] is not None:
        source=decelerate(source,**cfg['braking'])
    return source
