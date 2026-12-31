"""Synthetic clocks and exposure checks, no physical qualification."""
import json
from xml.etree import ElementTree

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_bare as audit
from workbench.research.analysis.go2_gen2_grip_sweep import _unloaded
from workbench.research.experiments.go2_compound_domains import HOME
from workbench.research.experiments.go2_gen2_arm_table import ARM_ORDER
from workbench.research.experiments.go2_gen2_payload import MODEL


def _trial():
    c = dict(name="bare-clock", scene="test", key="W", path="D2", boot=True,
             gen2_ideal=True, gen2_walk_support="gravity", arm_diagnostics=True, n=350, tail=300,
             robust=dict(mode="gen2", path="/test/agent.npz", sha256="test"),
             gen2_surface=dict(normal=[1., 0.], offset_m=0., before=.72, after=.72))
    n = c["n"]+c["tail"]
    r = np.zeros((n+1, 59))
    r[:, 0] = np.arange(n+1)
    r[:, 1] = np.minimum(r[:, 0], c["n"])*.008
    r[:, 3] = .3
    r[:, 9] = 1.
    r[1:c["n"]+1, 9] = 0.
    r[1:c["n"]+1, 14] = .8
    r[:c["n"], 56] = .8
    r[:, 10:14] = 42.
    r[:, 44:56:3] = r[:, 1:2]
    w = np.zeros((n, 19))
    w[:, 0] = 1.
    sensors = np.zeros((n, 26))
    sensors[:, :2] = r[:-1, :1]
    sensors[:, 2:14] = np.repeat(HOME, [1, 1, 5, 5])
    targets = np.zeros((n, 50))
    targets[:, 0] = r[:-1, 0]
    obs = np.zeros((n, 52))
    obs[:, :3] = r[:-1, 56:]
    reaction = np.zeros((n, 4, 3))
    reaction[..., 2] = r[1:, 10:14]
    model = ElementTree.parse(MODEL)
    links = [x.get("name") for x in model.findall("link")]
    mass = _unloaded(model, links)["mass"]
    gravity = np.zeros((n+181, 17))
    gravity[:, 2] = 1.
    gravity[:, 3:] = .1
    arm = np.zeros((n, 3, 14))
    arm[:, 1] = gravity[180:-1, 3:]
    z = dict(rows=r, write=w, fault=np.asarray(""), case=np.asarray(json.dumps(c)),
             trace=np.zeros((n, 39)), ms=np.zeros((n, 5)), stages=np.full(n+1, "walk"),
             attempts=[], boot=True, source=np.tile([2, 0, -1, -1, -1, 0, 0], (n, 1)),
             boundary=np.zeros(3), prep=np.zeros(5), robust_feedback=obs, robust_targets=targets,
             robust_phase=np.full(n, "walk"), robust_policy_raw=np.zeros((n, 12)),
             knee_z=np.full((n+1, 4), .16), links=np.asarray(links), g2_mass=mass,
             arm_joint_names=np.asarray(ARM_ORDER), arm_log=arm, arm0=np.r_[sensors[0, 2:14], 0., 0.],
             arm_dq0=np.zeros(12), g2_basis=np.full((14, 3), .1), g2_support=gravity,
             rl_sensors=sensors, rl_checkpoint="test", rl_updates=10, mu=np.full(4, .8),
             gen2_material=np.full((n, 4), .72), gen2_reaction=reaction)
    stand = dict(joints=np.zeros(12), feet=np.zeros((4, 3)), body=np.array([0., 0., .3]),
                 rpy=np.zeros(3))
    return c, z, stand


def test_bare_gravity_and_nominal_reference():
    c, z, stand = _trial()
    row = audit.score(c, z, stand)
    assert row["passed"] and row["observed"] and row["precise_stand"]
    assert row["role"] == "agent" and row["arm"]["prescribed_home"]
    assert not any(row["arm"]["commanded_axes"]) and not row["arm"]["simultaneous_ticks"]
    assert row["arm"]["engine_mass_kg"] == pytest.approx(19.80310993)
    json.dumps(row, allow_nan=False)
    z["rl_sensors"][12, 2] += .01
    row = audit.score(c, z, stand)
    assert row["stand"] and not row["passed"] and not row["observed"]
    assert row["first_violation"]["reason"] == "arm_home_not_verified"


@pytest.mark.parametrize("field", ["mass", "force", "clock", "terrain", "noise"])
def test_unverified_bare_measurements_fail_closed(field):
    c, z, stand = _trial()
    if field == "mass":
        z["g2_mass"][0] += .1
    elif field == "force":
        z["arm_log"][15, 1, 3] += .05
    elif field == "clock":
        z["rl_sensors"][15, 1] -= 1.
    elif field == "terrain":
        z["terrain_ground"] = np.zeros((651, 5))
    elif field == "noise":
        c["robust"]["sigma"] = .12
    with pytest.raises(ValueError):
        audit.score(c, z, stand)


def test_knee_footprint_and_missing_exposure_are_distinct(monkeypatch):
    c, z, stand = _trial()
    row = audit.score(c, z, stand)
    z["terrain_ground"] = np.zeros((651, 5))
    z["terrain_knee_ground"] = np.zeros((651, 4))
    z["terrain_knee_ground"][300, 0] = .015
    diagnosis = dict(ok=True, complete=True, exposed=False, ticks=650,
                     coverage_errors=["terrain_missing_contact"],
                     knee=dict(measured=True, minimum_mm=[145., 160., 160., 160.]))
    monkeypatch.setattr(audit.terrain, "audit", lambda *args: diagnosis)
    row = audit._terrain(c, z, row)
    assert row["clearance"]["first_front_below_150mm"] == 300
    assert row["clearance"]["min_knee_m"][0] == pytest.approx(.145)
    assert not row["passed"] and not row["observed"]
    assert row["balance"] and row["stand"] and row["command"]
    assert row["first_violation"]["reason"] == "terrain_not_reached"
    assert row["first_motion_violation"] is None
    diagnosis["knee"]["measured"] = False
    with pytest.raises(ValueError, match="exact terrain knee"):
        audit._terrain(c, z, row)
