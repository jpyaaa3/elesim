"""Audit a single yaw reversal and the actual outgoing D2 braking request.

Use with the registered four-axis panel, actor replay, measured motion and
Stand audits. A logged request or an interrupted prefix cannot prove tracking.
"""
import numpy as np

from .go2_compound_score import commanded, solver_audit
from .go2_gen2_brake_ramp_check import _check_ramp
from .go2_robust_acceptance_registry import require
from .go2_robust_acceptance_trials import audit_targets
from ..experiments.go2_robust_factor_design import COMMANDS


def _switch(case):
    changes = case.get("switch")
    require(case.get("key") in COMMANDS and type(case.get("n")) is int
            and isinstance(changes, (list, tuple)) and len(changes) == 1
            and isinstance(changes[0], (list, tuple)) and len(changes[0]) == 2
            and not {"cmd", "physical", "delay", "gyro_sigma", "r_home"} & case.keys(),
            "expected a single compound turn reversal")
    tick, after = changes[0]
    before = commanded(dict(key=case["key"]), 0)[0]
    require(type(tick) is int and 50 <= tick <= case["n"]-50
            and isinstance(after, (list, tuple)) and all(type(x) in (int, float) for x in after)
            and np.array_equal(after, before*[1., 1., -1.]),
            "translation changed, yaw not reversed or insufficient tracking time")
    return tick


def _writer(z, case, ticks, active):
    # The actor uses the unscaled command on every tick. It must see the
    # same state as the independent physical record for this zero-delay panel.
    writes = z["write"]
    require(all(solver_audit(z, case, writes)) and np.isfinite(writes).all()
            and case.get("ablate") in (None, "off") and "robust_policy_raw" in z,
            "unverified independent D2 writer")
    rows = z["rows"][:-1]
    expected = np.c_[rows[:, 56:], np.deg2rad(rows[:, 4:7]), rows[:, 14:20],
                     rows[:, 10:14], rows[:, 20:56]]
    require(z["robust_feedback"].shape == (ticks, 52)
            and np.allclose(z["robust_feedback"], expected, atol=1.e-9, rtol=0.)
            and np.all(z["robust_phase"][:active] == "walk"), "different physical actor input")
    return audit_targets(z, case, "off" if case.get("ablate") == "off" else "candidate")


def check(z, case, ref, *, profile):
    """Check decisions, 50 Hz actuator dispatch, final leg writes and taper."""
    switch = _switch(case)
    result = _check_ramp(z, case, ref, profile=profile)
    ticks, n = result["physical_ticks"], case["n"]
    active = min(ticks, n)
    actuator = _writer(z, case, ticks, active)
    requests = z["trace"][:active, :3]
    # A 100 Hz request on an odd tick affects CTS on the next even tick.
    # The brake starts from the last *request*, even if it was held by CTS.
    require(np.array_equal(z["timing"][:active, 0] > 0, np.arange(active) % 2 == 0),
            "missing or extra walking CTS dispatch")
    require(np.all(requests[:, 2]*z["rows"][:active, 58] > 0.), "wrong commanded yaw sign")
    first = switch+switch % 2
    dispatched = first < active
    return dict(result, switch_tick=switch, dispatch_tick=first if dispatched else None,
                dispatch_request=requests[first].tolist() if dispatched else None,
                last_request=requests[n-1].tolist() if ticks >= n else None,
                actuator=actuator)
