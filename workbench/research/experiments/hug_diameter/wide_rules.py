"""Outer chart dispatch. Only estimated inputs are available to these rules."""
import numpy as np

from .wide_small_refined import rule
from .wide_seated import seated


def select(d):
    if 50 <= d <= 100:
        return 'tip_side'
    if 217.5 <= d <= 250:
        from .wide_frontier import choose
        return choose(d)
    if 188 <= d < 217.5:
        return 'gravity_release'
    if 172.5 <= d < 188:
        return 'lateral_seat'
    raise ValueError('outside_outer_domain')


def seat_config(d, xy):
    """The advancing stroke can no longer compensate beyond the reference."""
    from .wide_lift_wrap import pregrip
    reference = pregrip(d, -25., 8.)['linear_reference_solver_y_mm']
    side = 52. if xy[1] > reference else 54.
    relief = float(np.interp(d, [175., 180., 185.], [1.75, 1.7, 1.65]))
    return dict(reference_depth_mm=reference, radial_offset_mm=side, relief_deg=relief)


def slide_config(d):
    # The smaller roll-start aperture needs a later, larger release.
    if d < 195.:
        delta=float(np.clip((195.-d)/5.,0.,1.))
        return dict(width=5.,extra=15.,relief=1.5+.3*delta,when=858+17*delta,cap=0.)
    # Free D205 needs a further 0.1 deg of relief for the centre to reach
    # the platform before the load transfers. The fixed D210 replica is
    # already close to tipping off the opposite side at that same relief.
    relief = float(np.interp(d, [200., 205.], [1.5, 1.6]))
    when = float(np.interp(d, [205., 210.], [858., 875.]))
    return dict(width=5.,extra=15.-min(2.,max(0.,(d-210.)*.4)),
                relief=relief,when=when,cap=0.)


def gravity_path(d, q, xy):
    if d >= 210.5:
        from .wide_advance import advance
        from .wide_lift_wrap import pregrip
        # Beyond the rail end the rod starts forward of the cradle.
        # Shorten the bend delay to receive the load before the free
        # standing body lets the centre escape off the rear edge.
        ref = pregrip(d, -25., 8.)['linear_reference_solver_y_mm']
        far = xy[1] > ref+9.
        settings = dict(width=1., extra=11. if far else 11.5,
                        lead=-6 if far else -16, relief=1.6 if far else 1.65,
                        when=875 if far else 877)
        if d < 213.5:
            # Transfer the weight before the elbow crosses horizontal.
            beyond = d < 212.5 and -xy[0] > d/2.+np.hypot(35.,44.) and xy[1] < ref-6.
            settings.update(relief=1.7 if beyond else 1.8, when=875)
        elif d < 214.5:
            # Across the last 6 mm of rail travel, blend the D210/D215
            # approach. Further in, increase relief beyond the swept corner.
            if ref-6. <= xy[1] <= ref+9.:
                t=(d-210.)/5.
                settings.update(width=5.-4.*t, extra=15.-3.5*t,
                                lead=-16*t, relief=1.6, when=875)
            else:
                outside=-xy[0] > d/2.+np.hypot(35.,44.)
                settings.update(relief=1.8 if outside else 1.7, when=875)
        elif d >= 216.5:
            # Early housing strike limits radial aim before relief begins.
            settings.update(width=0.,extra=11.,lead=-16,when=875,relief=1.25)
        elif d >= 215.5:
            # On the intermediate stroke the fixed replica overshoots.
            # This is an empirical fit to the release sweep, not a certificate.
            stroke=max(0.,ref-xy[1]-6.)
            settings.update(extra=11.5,lead=-16,when=877,
                            relief=1.49 if 2. <= stroke <= 11. else 1.51)
        path, offset = advance(d, q, xy, **settings)
        settings.update(reference_depth_mm=ref, far_side=bool(far))
    else:
        settings = slide_config(d)
        # On the first wider approach the initial loaded tangent can
        # exceed 49 degrees, sending the cylinder into the housing on
        # release. Bound the aim, leaving the measured centre untouched.
        if d < 192.5:
            xy = (max(xy[0], -d/2.-58.), xy[1])
        path, offset = seated(d, q, xy, **settings)
        if d < 192.5:
            settings["aim_limit_mm"] = 58.
    return path, dict(approach='capped tangent', lift='release while inclined',
                      lateral_retry_mm=offset, **settings)


def outer(choice,d,a,b,k,w,q,sol,*,planner):
    if choice == 'tip_side':
        return rule(d,a,k,w,q,sol)[1]
    if choice == 'lateral_seat':
        from .wide_medium import pocket, settle
        settings = seat_config(d, sol['xy_mm'])
        base = pocket(d, q, sol['xy_mm'], settings['radial_offset_mm'])
        return settle(base, settings['relief_deg'])
    if choice == 'gravity_release':
        return gravity_path(d,q,sol['xy_mm'])[0]
    from .wide_frontier import solve
    return solve(planner,choice,d,q,sol['xy_mm'])


def provenance(family,d,contact,w):
    if family=='gravity_release':
        return None, gravity_path(d, contact['q_deg'], contact['xy_mm'])[1]
    if family == 'lateral_seat':
        return None, dict(approach='lateral pocket', lift='axial release to node1/2 seat',
                          **seat_config(d,contact['xy_mm']))
    from .wide_frontier import configuration, fit_provenance
    xy=contact['xy_mm']
    return None,dict(configuration(family,d,xy), coefficient_sources=fit_provenance(family,d,xy))
