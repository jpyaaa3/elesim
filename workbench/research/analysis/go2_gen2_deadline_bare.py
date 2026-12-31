"""Score unloaded and mixed terrain trials without changing the public map.

The caller authenticates the experiment, receipt and checkpoint before using
this row-level adapter. Unloaded Home cases verify a stationary prescribed
arm. They do not provide any evidence of moving a payload.
"""
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_gen2_deadline_map as base
from . import go2_gen2_mixed_terrain as terrain


def _plant(z):
    from .go2_gen2_grip_sweep import _unloaded
    from ..experiments.go2_gen2_arm_table import ARM_ORDER
    from ..experiments.go2_gen2_payload import MODEL
    base._require(base._pin(MODEL) ==
                  "a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157",
                  "different bare physical model")
    names = z["links"].tolist()
    model = ElementTree.parse(MODEL)
    base._require(len(set(names)) == len(names)
                  and set(names) == {x.get("name") for x in model.findall("link")}
                  and z["arm_joint_names"].tolist() == ARM_ORDER, "bare joint or link order")
    mass = _unloaded(model, names)["mass"]
    actual = np.asarray(z["g2_mass"])
    base._require(actual.shape == mass.shape and np.allclose(actual, mass, atol=2.e-6, rtol=0),
                  "unexpected payload on bare trial")
    return float(actual.sum())


def _ideal_arm(case, z):
    from ..experiments.go2_compound_domains import HOME, TRACKING
    base._require(case.get("gen2_ideal") is True and case.get("gen2_walk_support") == "gravity"
                  and case.get("arm_diagnostics") is True and not case.get("dynamic")
                  and not any(k in case for k in ("domain", "gen2_carry", "gen2_probe",
                                                "gen2_impacts", "gen2_dynamic_support"))
                  and not any(k in z for k in ("held_samples", "g2_impact_pose", "arm_target")),
                  "unregistered bare arm")
    ticks, warm = len(z["write"]), case.get("settle", 180)
    support, basis, arm, sensors = (z[k] for k in ("g2_support", "g2_basis", "arm_log", "rl_sensors"))
    base._require(ticks > 0 and support.shape == (warm+ticks+1, 17) and basis.shape == (14, 3)
                  and arm.shape == (ticks, 3, 14) and sensors.shape == (ticks, 26)
                  and all(np.isfinite(x).all() for x in (support, basis, arm, sensors))
                  and z["arm0"].shape == (14,) and z["arm_dq0"].shape == (12,)
                  and np.array_equal(sensors[:, 0], np.arange(ticks))
                  and np.array_equal(sensors[:, 1], np.arange(ticks))
                  and np.array_equal(sensors[0, 2:14], z["arm0"][:12])
                  and np.array_equal(sensors[0, 14:], z["arm_dq0"]), "bare arm observation clock")
    orientation = Rotation.from_euler("xyz", z["rows"][:, 4:7], degrees=True)
    up = orientation.inv().apply([0., 0., 1.])
    effort = support[warm:warm+ticks, 3:]
    error = float(abs(effort-arm[:, 1]).max())
    base._require(np.allclose(support[warm:, :3], up, atol=2.e-6, rtol=0)
                  and np.allclose(support[:, 3:], support[:, :3] @ basis.T, atol=1.e-9, rtol=0)
                  and error < 2.e-5, "inconsistent gravity support readback")
    target = np.repeat(HOME, [1, 1, 5, 5])
    tolerance = np.repeat(TRACKING, [1, 1, 5, 5])
    ratio = float(np.max(abs(sensors[:, 2:14]-target)/tolerance))
    return dict(mode="bare", payload_kg=0., payload_center_m=None, engine_mass_kg=_plant(z),
                tracking=ratio <= 1., worst_tracking_ratio=ratio, reached=ratio <= 1.,
                prescribed_home=True, gravity_readback_error=error,
                commanded_axes=[False]*4, simultaneous_ticks=0, braking_four_axes_ticks=0)


def _bare(case, z, stand):
    rules = base.criteria(case)
    rows, w, fault = z["rows"], z["write"], str(z["fault"])
    ticks = len(w)
    base._require(case["path"] == "D2" and case["tail"] == rules.tail and ticks > 0
                  and case["robust"]["mode"] == "gen2" and not case["robust"].get("sigma")
                  and str(z["rl_checkpoint"]) == case["robust"]["sha256"],
                  "unsupported bare motion, checkpoint or tail")
    base.history(z, case, rows, w, z["ms"], fault)
    base._require(all(base.solver_audit(z, case, w)), "unverified bare leg ownership")
    base.check_force(z, case, dict(audited=True, solo=True, ticks=ticks, fault=fault))
    motor = base.audit_targets(z, case, case.get("ablate", "dr"))
    stop = base.analyze(case, z, stand)
    mask, _ = base._dynamics(rows, case["n"], rules)
    arm = _ideal_arm(case, z)
    surface = base.exposure(z, case)
    events = []
    for reason in ("recovery", "reposition", "low_body", "support_loss"):
        base._event(events, stop[reason]["first_tick"], "balance", reason)
    t = stop["first_excess_tick"]
    if t is not None:
        base._event(events, t, "balance", "tilt", limit_deg=rules.tilt,
                    excess_deg=float(abs(rows[t, 4:6]).max()-rules.tilt))
    if fault or not stop["complete"]:
        base._event(events, ticks, "balance", fault or "incomplete")
    if not stop["functional"]["ok"]:
        first = stop["functional"]["first_violation"]
        base._event(events, first if first is not None else ticks, "stand", "functional_stand")
    tracking = base.motion(case, rows, mask, [], events, dispatch=z.get("gen2_dispatch"))
    if not surface["reached"]:
        base._event(events, min(ticks, case["n"]), "exposure", "floor_not_reached")
    if not arm["reached"]:
        base._event(events, ticks, "exposure", "arm_home_not_verified")
    phases = z["robust_phase"]
    for event in events:
        k = event["tick"]
        event.update(phase=base._phase(case, k, []), writer="D2",
                     servo_phase=str(phases[max(0, min(k-1, ticks-1))]))
    events.sort(key=lambda e: e["tick"])
    calibrated = dict(writer=True, motor=True, sensor_clock=True, commanded=True,
                      arm=arm["tracking"], stationary_home=arm["reached"],
                      floor=surface["reached"], complete=stop["complete"])
    gates = {e["gate"] for e in events}
    return dict(key=case["key"], role=case.get("gen2_screen", Path(case["robust"]["path"]).stem),
                scene=case["scene"], ticks=ticks, checkpoint=str(z["rl_checkpoint"]),
                updates=int(z["rl_updates"]), fault=fault,
                writer=dict(owner="D2", writes=ticks, solver_calls=0, **motor),
                calibration=calibrated, observed=all(calibrated.values()),
                balance="balance" not in gates, stand="stand" not in gates,
                precise_stand=stop["strict"]["ok"], command="command" not in gates,
                passed=bool(not events and all(calibrated.values())),
                first_violation=events[0] if events else None, violations=events,
                first_motion_violation=next((e for e in events if e["gate"] != "exposure"), None),
                tracking=tracking, stop=stop, arm=arm, impact=[],
                material=dict(boundary=surface["boundary"], reached=surface["reached"],
                              transitioned_feet=surface["transitioned_feet"]),
                clearance=base._clearance(case, z),
                roll_deg=float(abs(rows[:, 4]).max()), pitch_deg=float(abs(rows[:, 5]).max()))


def _terrain(case, z, row):
    evidence = terrain.audit(z, case)
    base._require(evidence["ok"] and evidence["ticks"] == row["ticks"]
                  and evidence["knee"]["measured"], "missing exact terrain knee measurements")
    # Knee height is recorded in world coordinates. A footprint and a knee
    # can have millimetres of different elevation on the same ripple.
    gap = z["knee_z"]-z["terrain_knee_ground"]
    measured = base._clearance(case, dict(rows=z["rows"], knee_z=gap))
    np.testing.assert_allclose(np.asarray(measured["min_knee_m"])*1000.,
                               evidence["knee"]["minimum_mm"], rtol=0, atol=1.e-8)
    row["clearance"] = dict(measured, reference="ground_at_knee_xy")
    row["terrain"] = evidence
    row["calibration"]["terrain"] = bool(evidence["complete"] and evidence["exposed"])
    row["observed"] = all(row["calibration"].values())
    if not evidence["exposed"]:
        k = row["ticks"]
        row["violations"].append(dict(tick=k, gate="exposure", reason="terrain_not_reached",
                                      coverage=evidence["coverage_errors"], writer="D2",
                                      phase=base._phase(case, k, []),
                                      servo_phase=str(z["robust_phase"][k-1])))
        row["first_violation"] = row["violations"][0]
    row["passed"] = bool(row["passed"] and row["observed"])
    return row


def score(case, z, stand=None):
    """Same API as deadline_map.score. Full terrain coverage is additional evidence."""
    base._require(("gen2_terrain" in case) == ("terrain_ground" in z),
                  "different declared and logged terrain")
    if "gen2_carry" in case:
        base._require(not case.get("gen2_ideal"), "mixed arm modes")
        row = base.score(case, z, stand)
    else:
        row = _bare(case, z, stand)
    return _terrain(case, z, row) if "gen2_terrain" in case else row
