"""Bound the first hind-foot retraction by measured landing compression."""
import numpy as np


def preload(brake, s, active, delta, adjustment):
    """Preserve a small part of the downward reach until the second sample.

    An early impact can leave a foot below the other three while its renewed
    support is still unconfirmed. Use the current gap, up to 2 mm, without
    extending beyond the original floor target or changing anchor xy.
    """
    leg = brake.leg
    if (brake.done or leg not in (2, 3) or brake.bearing != 1
            or brake.step != brake.swing_ticks or s.loads[0, leg] <= 5.):
        return adjustment
    z = s.feet[0, :, 2]
    compression = np.median(np.delete(z, leg)) - z[leg]
    i = active.index(leg)
    keep = min(.002, compression, adjustment[i, 2] - delta[leg, 2])
    if keep > 0.:
        adjustment = adjustment.copy()
        adjustment[i, 2] -= keep
    return adjustment


def preserve_pending(brake, previous, active, delta, adjust):
    """Keep the hind toe's vertical reach through the first bearing sample.

    The load-dependent floor weight starts decaying before the second sample
    can confirm touchdown. Preserve only this tick's downward adjustment.
    The next tick still starts from the normal decayed weight.
    """
    leg = brake.leg
    if (leg not in (2, 3) or brake.bearing != 1 or brake.step < brake.swing_ticks
            or leg not in active or delta[leg, 2] >= 0.):
        return adjust
    row = active.index(leg)
    target = previous[leg] * delta[leg, 2]
    if target >= adjust[row, 2]:
        return adjust
    result = adjust.copy()
    result[row, 2] = target
    return result


def preserve_late(brake, previous, active, delta, adjust):
    """Hold a large late retraction for the single confirmation interval.

    Once the first pair is down, the other hind leg can still be searching
    below its nominal touchdown height. With 20% floor-weight decay, an
    outstanding 25 mm reach can command 5 mm of lift in one 10 ms sample,
    half the entire 10 mm Stand height allowance. Keep on-time landings
    and smaller changes untouched. Never change the measured bearing count.
    """
    if len(brake.done) < 2 or brake.step <= brake.swing_ticks:
        return adjust
    held = preserve_pending(brake, previous, active, delta, adjust)
    if held is adjust:
        return adjust
    row = active.index(brake.leg)
    return held if adjust[row, 2] - held[row, 2] > .005 + 1.e-12 else adjust


def pending_floor_weight(brake, previous, current, delta):
    """Delay one decay step when a late rear toe would retract before confirmation.

    The same blend sets all three coordinates. Starting the decay after
    confirmation prevents both lateral drag and a double step on release.
    """
    leg = brake.leg
    if (leg not in (2, 3) or len(brake.done) < 2 or brake.bearing != 1
            or brake.step <= brake.swing_ticks or delta[leg, 2] >= 0.):
        return current
    if (current[leg]-previous[leg])*delta[leg, 2] <= .005 + 1.e-12:
        return current
    result = current.copy()
    result[leg] = previous[leg]
    return result


def paired_floor_weight(brake, previous, current, delta):
    """Keep late hind reach until the tripod can actually release its last forefoot."""
    weight = pending_floor_weight(brake, previous, current, delta)
    if weight is not current and len(brake.done) == 2:
        brake.pending_hind = brake.leg
    hind = getattr(brake, 'pending_hind', None)
    if hind is None:
        return weight
    if (len(brake.done) == 3 and brake.done[-1] == hind and brake.leg is None
            and brake.phase == 'transfer' and delta[hind, 2] < 0.):
        weight = weight.copy()
        weight[hind] = max(previous[hind], current[hind])
    elif brake.leg != hind or brake.bearing != 1:
        brake.pending_hind = None
    return weight


def debit_forefoot_wait(brake, sample, ticks=1):
    """Charge one 20 ms support delay to the optional forefoot swing extension."""
    if not brake.guarded or len(brake.done) != 1 or brake.done[0] < 2:
        return
    if brake.leg is None and brake.phase == "transfer":
        brake.forefoot_wait = getattr(brake, "forefoot_wait", 0) + 1
    elif (brake.leg == 3 - brake.done[0] and brake.step == 0
          and getattr(brake, "forefoot_wait", 0) >= 2
          and brake.swing_ticks > brake.front_ticks):
        sign = 1 if brake.leg == 1 else -1
        if sign * sample.rpy[0, 0] > 0 and sign * sample.omega[0, 0] > 0:
            brake.swing_ticks = max(brake.front_ticks, brake.swing_ticks - ticks)


def search_load(brake, sample):
    """Add at most 2 N per late swing sample, tapering after touchdown."""
    load = getattr(brake, 'search_load', 0.)
    if len(brake.done) == 2 and brake.leg in (2, 3) and brake.step >= brake.swing_ticks+2:
        brake.search_hind = brake.leg
        if sample.loads[0, brake.leg] < 15.:
            load = min(12., load+2.)
    else:
        load = max(0., load-2.)
    brake.search_load = load
    return load
