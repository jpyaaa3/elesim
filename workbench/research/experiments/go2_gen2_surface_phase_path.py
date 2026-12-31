"""Explicit phase790 training paths. The pinned field worker never imports this module."""
from hashlib import sha256

import numpy as np

if __package__:
    from . import go2_gen2_carry as carry
else:
    import go2_gen2_carry as carry


# Each training seed has four controls that finish moving before release.
# These clocks describe physical inputs only and are never policy observations.
_PHASE790 = {
    226101: {"WE": (494, 0), "AQ": (496, 157), "DQ": (483, 0), "SE": (507, 70),
             "WQ": (514, 100), "AE": (476, 0), "SQ": (503, 0), "DE": (487, 129)},
    226102: {"WE": (474, 144), "DQ": (516, 80), "AQ": (505, 0), "SE": (485, 0),
             "WQ": (509, 0), "SQ": (481, 92), "AE": (492, 114), "DE": (498, 0)},
}


def phase790_clock(seed, key, half):
    if (type(seed) is not int or not isinstance(key, str) or key not in _PHASE790.get(seed, {})
            or type(half) is not int or half != (210 if seed == 226101 else 212)):
        raise ValueError("unregistered four-axis phase clock")
    return _PHASE790[seed][key]


def _checked(case):
    """Check the source certificate and the retimed certificate independently."""
    half = case["gen2_probe"]["half_ticks"]
    n, post = phase790_clock(case.get("seed"), case.get("key"), half)
    cfg = case["gen2_carry"]
    if (case.get("split") != "train" or case.get("gen2_grip_sweep") is not True
            or case.get("n") != n or cfg["expected"]["payload"]["mass_kg"] != .5
            or ("gen2_brake_sweep" in case) != bool(post)):
        raise ValueError("invalid phase790 gripper timing")
    if not post:
        return case, carry.commanded_path(case)

    # The original validator checks the entire plant, geometry, controller,
    # training signature and unshifted arm clock against the source checksum.
    source = dict(case)
    stamp = source.pop("gen2_brake_sweep")
    if not isinstance(stamp, dict) or not all(type(stamp.get(k)) is int for k in
                                              ("start", "last", "release", "post_ticks")):
        raise ValueError("invalid phase790 stamp")
    cert = cfg["certificate"]
    source["gen2_carry"] = dict(cfg, certificate=dict(cert, path_sha256=stamp.get("source_sha256")))
    original = carry.commanded_path(source)
    start, last = n + post - 2*half, n + post
    path = np.tile(original[0], (len(original), 1))
    path[181+start:182+last] = original[181:182+2*half]
    digest = sha256(path.tobytes()).hexdigest()
    expected = dict(profile="phase790", start=start, last=last, release=n, post_ticks=post,
                    source_sha256=sha256(original.tobytes()).hexdigest(), path_sha256=digest)
    if (start < 0 or not start+half < n < last < n+200
            or stamp != expected or cert["path_sha256"] != digest):
        raise ValueError("different phase790 gripper path")
    return source, path


def commanded_path(case):
    return _checked(case)[1]


def trajectory(case):
    """Return every 100 Hz target from launch through the final moving sample."""
    path = commanded_path(case)
    last = case.get("gen2_brake_sweep", {}).get("last", 2*case["gen2_probe"]["half_ticks"])
    return path[181:182+last].copy()


def common_plant(trials):
    """Verify each clock and invoke the original batch and parent checks."""
    trials = tuple(trials)
    carry.common_plant([_checked(case)[0] for case in trials])
    return trials[0]["gen2_carry"]
