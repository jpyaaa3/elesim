"""Public G500 regression. Only execute registered 100 Hz arm targets.

Each trajectory holds unused axes at Home. Its geometry approval is separate
from the approval of the reference four-axis motion. No direct endpoint move
or alternate release clock is authorized.
"""
from hashlib import sha256

import numpy as np

if __package__:
    from . import go2_gen2_carry as base
    from .go2_gen2_deadline_contract import digest
    from .go2_gen2_grip_sweep import envelope, full_path
else:
    import go2_gen2_carry as base
    from go2_gen2_deadline_contract import digest
    from go2_gen2_grip_sweep import envelope, full_path


BOUND = None
AXES = {"WQ": (1, 2), "SE": (0, 3), "AE": (1, 2, 3), "DQ": (0, 2, 3)}
MODEL = "9ccb811788507ae25597df7cffa02a976ebc492bad3943da6d3c12537c0722ac"
SCOPE = "G500 public 100 Hz partial arm regression"
check_xml = base.check_xml


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def project(key, q):
    """Select measured clock columns without scaling the active derivatives."""
    _require(key in AXES, "unregistered partial arm direction")
    q = np.asarray(q, dtype="<f8")
    limits = envelope(q)
    _require(limits["half_ticks"] == 220, "different 1001 carrier duration")
    enabled = np.isin(np.arange(4), AXES[key])
    projected = np.where(enabled, q, q[0])
    limits["axes"] = list(AXES[key])
    for field in ("speed_fraction", "peak_accel"):
        limits[field] = np.where(enabled, limits[field], 0.).tolist()
    return projected, limits


def _checks(probe, q, limits):
    gaps = np.asarray(probe["body_floor_min_mm"])
    margin = probe["legacy_segment"]["minimum_margin_m"]
    _require(all(probe[k]["accepted"] is True for k in ("pilot_tickwise","sim_samples","legacy_segment"))
             and probe["direct_allowed"] is False and probe["arm"] == "sweep"
             and probe["trace_substeps"] is False and probe["pulse_tick"] is None
             and probe["point"] is None and gaps.shape == (2,) and np.isfinite(gaps).all()
             and gaps.min() > 20. and np.isfinite(margin) and margin > 0.,
             "missing partial arm collision approval")
    _require(probe["target_sha256"] == sha256(q.tobytes()).hexdigest()
             and np.array_equal(probe["q"], q) and np.array_equal(probe["peak"], q[len(q)//2])
             and np.allclose(probe["peak_abs_speed"], abs(np.diff(q,axis=0)).max(axis=0)/.01,
                             rtol=0.,atol=1.e-12)
             and all(np.allclose(probe[k], value, rtol=0.,atol=1.e-12)
                     and np.shape(probe[k]) == np.shape(value) for k,value in limits.items()),
             "changed partial arm target or rate")


def resolve(source, bindings):
    """Authenticate against external pins, then reconstruct both 1001 and 1012."""
    key = digest(source)
    _require(bindings and key in bindings, "unknown public partial arm source")
    actual = dict(source)
    previous = actual.pop("axes_reference")
    cfg = actual["gen2_carry"]
    _require(set(previous) == {"gen2_probe","gen2_brake_sweep","arm_certificate",
                                 "name","split","scene","certificate"},
             "different carrier fields")
    prev = dict(previous)
    origin = dict(actual,gen2_carry=dict(cfg,certificate=prev.pop("certificate")),**prev)
    _require(digest(origin) == bindings[key] and actual["split"] == "screen"
             and actual["path"] == "D2" and actual["tail"] == 300
             and cfg["expected"]["mode"] == "G" and cfg["expected"]["payload"]["mass_kg"] == .5
             and cfg["expected"]["model_sha256"] == MODEL
             and sha256(cfg["robot_xml"].encode()).hexdigest() == MODEL,
             "wrong public G500 reference")
    reference = base.commanded_path(origin)
    arm = actual["arm_certificate"]
    _require(dict(arm,checker_hash=prev["arm_certificate"]["checker_hash"]) == prev["arm_certificate"]
             and arm["accepted"] is True, "different arm source or tracking uncertainty")
    q, limits = project(actual["key"], prev["gen2_probe"]["q"])
    _checks(actual["gen2_probe"], q, limits)
    n = actual["n"]
    start = n-330
    last = n+110
    raw = full_path(q,n)
    full = np.tile(q[0], (len(reference),1))
    full[181+start:182+last] = q
    enabled = np.isin(np.arange(4), AXES[actual["key"]])
    pin = sha256(full.tobytes()).hexdigest()
    _require(np.array_equal(full,np.where(enabled,reference,reference[0]))
             and actual["gen2_brake_sweep"] == dict(
                 start=start,last=last,release=n,source_sha256=sha256(raw.tobytes()).hexdigest(),
                 path_sha256=pin)
             and cfg["certificate"] == dict(scope=SCOPE,path_samples=len(full),path_sha256=pin,
                                            model_sha256=cfg["expected"]["source_sha256"]),
             "changed partial arm clock")
    return origin, full[181:182+last].copy()


def _targets(source):
    return resolve(source,BOUND)[1]


def validate(source):
    return _targets(source)[0].copy()


def common_plant(trials):
    rows = tuple(trials)
    base.common_plant([resolve(c,BOUND)[0] for c in rows])
    return rows[0]["gen2_carry"]


class HeldTrace(base.HeldTrace):
    def __init__(self, ab, robot, arms, case):
        origin, _ = resolve(case, BOUND)
        super().__init__(ab,robot,arms,origin)
