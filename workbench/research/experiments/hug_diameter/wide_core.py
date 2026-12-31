"""Transport strategies on the original contact charts. No outcome table."""
from functools import lru_cache
import numpy as np
from .blend import blend, validate, _inside
from .geometry import inverse_many
from .transfer import limits, transfer
from .wide_geometry import Chart
from .wide_trials import Sources
from .wide_lift import candidates


@lru_cache(maxsize=128)
def caps(d, kernel):
    try:
        return limits(d,.25,1.,kernel)
    except ValueError as error:
        return str(error)


def support_deg(d):
    # A shallow grip near D155 drifts during roll. Ease the additional
    # jaw demand as the original saddle takes over gravity support.
    return 6.*np.clip((165.-d)/5.,0.,1.)


def core_rule(d):
    """Use the aligned paths until the late hold drift, then the bend caps."""
    if 100 < d < 105:
        return 'delay_roll'
    if 105 < d < 115:
        return 'stop_drift'
    if 100 <= d <= 127.5:
        return 'brace' if d>100 else 'd100'
    if 127.5 < d <= 150:
        return 'relief'
    if 150 < d <= 165:
        return 'support' if d < 165 else 'base'
    if 165 < d < 172.5:
        return 'intercept'
    raise ValueError('outside_core')


class Planner:
    def __init__(self, prior):
        self.chart = Chart(prior)
        self.src = Sources(prior)
        self.kernel = self.chart.kernel

    @lru_cache(maxsize=256)
    def vertices(self, d):
        return self.chart.vertices(d)

    @lru_cache(maxsize=256)
    def lattice(self,d):
        return self.chart.lattice(d)['lattice']

    def methods(self, d, contact, w, choice, *, controls=False):
        """Callers supply estimated inputs. Multiple controls can share a lane."""
        w = np.array(w, float)
        q = contact['q_deg']
        a,b = self.src.commands(w)
        out = {}
        if controls or choice=='d100':
            out['d100'] = a
        if controls or choice=='d150':
            out['d150'] = b
        if (controls or choice=='relief') and 100 <= d <= 200:
            bound = caps(d,self.kernel)
            out['relief'] = bound if isinstance(bound,str) else transfer(a,*bound)
        if 100 <= d <= 150:
            for method in ('phase','brace'):
                if controls or choice==method or (method=='brace' and choice in ('delay_roll','stop_drift')):
                    out[method] = blend(method,q,d,*self.src.banks,self.vertices(d))[0]
            if choice in ('delay_roll','stop_drift'):
                from .wide_small_settle import apply, settle
                source=out['brace']
                if choice=='delay_roll':
                    out[choice]=apply(d,contact,source)[1]
                else:
                    # During the stationary hold a slow roll and proximal drift
                    # can restart the slip timer. Keep the distal preload intact.
                    stationary=settle(source,freeze=True)
                    amount=1.-abs(d-110.)/5.
                    out[choice]=stationary if amount==1. else source+amount*(stationary-source)
                if not controls:
                    del out['brace']
        if (controls or choice in ('support','base','intercept')) and 150 <= d <= 250:
            base = candidates(d,b,self.kernel,w,q)['base']
            if controls or choice=='base':
                out['base'] = base
            if choice=='support':
                from .extension_transfer import _ramp
                result = base.copy()
                result[:,3] -= np.deg2rad(support_deg(d))/5.*_ramp(np.arange(len(base)),755,937)
                out['support'] = validate(result)
            if choice=='intercept':
                from .wide_intercept import adjust, adjustments
                out['intercept'] = adjust(base, **adjustments(d,contact['xy_mm']))
        if controls and 85 <= d <= 95:
            from .wide_small_rule import controls as opening_controls
            out.update(opening_controls(d, a, b, self.kernel, w, q, contact))
        if choice not in out:
            from .wide_rules import outer
            out[choice] = outer(choice,d,a,b,self.kernel,w,q,contact,planner=self)
        if not isinstance(out[choice], str):
            validate(out[choice])
        return out

    def invert(self, d, xy):
        """Return chart hits and diagnostics for actual inverse queries."""
        v = self.vertices(d)
        for centre,hits in zip(xy,inverse_many(xy,d,kernel=self.kernel),strict=True):
            valid = []
            for contact in hits:
                try:
                    w = _inside(v, contact['q_deg'], 'chart')
                except ValueError:
                    continue
                # Preserve the input centre. The inverse solver reproduces
                # it to ~1e-10 mm, but a numerical round trip can change a
                # command hash when replanning an independent test point.
                valid.append((dict(contact,xy_mm=list(centre)),w))
            yield hits, valid
