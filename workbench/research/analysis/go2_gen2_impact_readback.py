"""Audit measured solver loads for a registered perturbation schedule."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from ..support.go2_gen2_impact_surface import Surface
    from ..experiments.go2_gen2_impact import parse_plan, schedule
    from ..experiments.go2_gen2_wrench import audit_impulse
else:
    from go2_gen2_impact_surface import Surface
    from go2_gen2_impact import parse_plan, schedule
    from go2_gen2_wrench import audit_impulse


def _samples(values, shape):
    data = np.asarray(values, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"missing finite measurements of shape {shape}")
    return data


def verify(events, stage, ticks, commands, readings, cleared, root_com, world_points):
    """world_points must come from the measured surface-link poses.

    Solver samples start with the post-injection read, then four independent
    substep reads. The solver reports moments about root COM, not link COM.
    """
    plan = schedule(events, stage, ticks)
    return _delivered(events, plan, commands, readings, cleared, root_com, world_points)


def _delivered(events, plan, commands, readings, cleared, root_com, world_points):
    n = sum(len(forces) for forces, _ in plan)
    if len(commands) != n:
        raise ValueError("wrong number of applied commands")
    measured = _samples(readings, (n, 5, 6)).copy()
    origin = _samples(root_com, (n, 3))
    points = _samples(world_points, (n, 3))
    residual = _samples(cleared, (n, 6))
    if np.any(residual):
        raise ValueError("uncleared wrench")
    reports = []
    offset = 0
    for event, (forces, deadline) in zip(events, plan):
        span = slice(offset, offset + len(forces))
        rows = commands[span]
        for i, row in enumerate(rows):
            if row["link"] != event.link or row["tick"] != event.start + i:
                raise ValueError("wrong link or tick")
            if not np.allclose(_samples(row["point_world_m"], (3,)), points[offset+i],
                               rtol=0., atol=1e-6):
                raise ValueError("wrong moving surface point")
            if not np.allclose(_samples(row["force_world_n"], (3,)), forces[i],
                               rtol=0., atol=1e-9):
                raise ValueError("changed pulse")
        data = measured[span]
        lever = _samples([r["com_world_m"] for r in rows], (len(rows), 3)) - origin[span]
        data[:, :, 3:] -= np.cross(lever[:, None, :], data[:, :, :3])
        request = np.array([np.r_[r["force_world_n"], r["torque_world_nm"]] for r in rows])
        if not np.allclose(data[:, 0], request, rtol=1e-5, atol=1e-5):
            raise ValueError("post-injection mismatch")
        report = audit_impulse(rows, data[:, 1:], residual[offset])
        if not report["passed"]:
            raise ValueError("substep audit failed")
        reports.append(dict(report, start=event.start, release=event.start + len(rows),
                            recovery_end=deadline, link=event.link))
        offset += len(rows)
    return reports


def verify_exposure(events, plan, z, poses):
    if __package__:
        urdf = Path("payload/data/models/assemblies/zed-mini/robot.physics.urdf")
    else:
        import os
        urdf = Path(os.environ["GO2_TRIAL_MODEL_DIR"])/"robot.physics.urdf"
    if sha256(urdf.read_bytes()).hexdigest() != "a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157":
        raise ValueError("different impact model")
    links = list(z["links"])
    frames = _samples(z["g2_onset_poses"], (len(events), len(links), 7))
    offset = 0
    results = []
    for event, (forces, _), frame in zip(events, plan, frames, strict=True):
        if not np.allclose(frame[links.index(event.link)], poses[offset], rtol=0., atol=1e-6):
            raise ValueError("inconsistent onset pose")
        surface = Surface(urdf, links, frame[:, :3], frame[:, 3:])
        results.append(surface.exposure(event))
        offset += len(forces)
    return results


def verify_trace(profile, z, ticks, *, planned_ticks=None):
    """Reconstruct surface positions from saved link poses, independent of apply_wrench."""
    horizon = ticks if planned_ticks is None else planned_ticks
    if ticks > horizon or (ticks < horizon and not str(z.get("fault", ""))):
        raise ValueError("unexpected short impact trial")
    return _verify_prefix(profile, z, ticks, horizon)


def _verify_prefix(profile, z, ticks, horizon):
    aborted = ticks < horizon
    events, plan = parse_plan(profile, horizon)
    if not profile["trace_substeps"]:
        raise ValueError("an unhooked replay cannot establish substep delivery")
    if z.get("domain_force", np.empty(0)).size:
        raise ValueError("unexpected legacy force")
    if aborted and ticks == 0 and not np.asarray(z["g2_motion"]).size:
        motion = np.empty((0, 3))
    else:
        motion = _samples(z["g2_motion"], (ticks, 3))
    if not np.array_equal(motion[:, 0], np.arange(ticks)):
        raise ValueError("missing physics tick")
    if aborted:
        # No generated samples beyond the physical stop. Keep the original
        # waveform prefix and deadline, never renormalize a truncated pulse.
        plan = [(f[:ticks-e.start], deadline) for e, (f, deadline) in zip(events, plan)
                if e.start < ticks]
        events = events[:len(plan)]
        if not events:
            if (json.loads(str(z["g2_wrench"])) != [] or any(np.asarray(z[key]).size for key in
                    ("g2_impact_pose", "g2_onset_poses", "g2_applied", "g2_origin", "g2_cleared"))):
                raise ValueError("force before registered onset")
            return []
    local = np.vstack([np.broadcast_to(e.point_local_m, forces.shape)
                       for e, (forces, _) in zip(events, plan)])
    poses = _samples(z["g2_impact_pose"], (len(local), 7))
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., rtol=0., atol=1e-5):
        raise ValueError("invalid measured orientation")
    w, v = poses[:, 3:4], poses[:, 4:]
    points = poses[:, :3] + local + 2*np.cross(v, np.cross(v, local) + w*local)
    reports = _delivered(events, plan, json.loads(str(z["g2_wrench"])), z["g2_applied"],
                         z["g2_cleared"], z["g2_origin"], points)
    for report, hit in zip(reports, verify_exposure(events, plan, z, poses), strict=True):
        report["surface"] = hit
        report["complete_impulse"] = report["release"] == report["recovery_end"]-50
        report["observed_recovery"] = ticks >= report["recovery_end"]
    return reports


def verify_pair(trace, normal):
    """Audit one scene twice, counting the instrumented replay only as evidence."""
    instrumented = json.loads(str(trace["case"]))
    plain = json.loads(str(normal["case"]))
    profile = instrumented["gen2_impacts"]
    if (profile["trace_substeps"] is not True
            or plain["gen2_impacts"]["trace_substeps"] is not False
            or plain["name"] == instrumented["name"]):
        raise ValueError("expected distinct traced and unhooked replays")
    expected = dict(plain, name=instrumented["name"],
                    gen2_impacts=dict(plain["gen2_impacts"], trace_substeps=True))
    if expected != instrumented:
        raise ValueError("changed replay inputs")
    ticks = plain.get("n", 350) + plain.get("tail", 220)
    reports = verify_trace(profile, trace, ticks)
    if len(normal["rows"]) != ticks+1 or len(normal["write"]) != ticks:
        raise ValueError("incomplete unhooked replay")
    if not np.array_equal(trace["g2_applied"][:, :1], normal["g2_applied"]):
        raise ValueError("changed unhooked input")
    shared = ("rows", "write", "stages", "fault", "source", "knee_z", "arm_log",
              "links", "g2_onset_poses", "g2_impact_pose", "g2_cleared", "g2_origin", "g2_wrench", "g2_motion")
    optional = ("arm_measured", "domain_contacts", "arm_target", "domain_force")
    for name in shared + tuple(k for k in optional if k in trace or k in normal):
        if name not in trace or name not in normal or not np.array_equal(trace[name], normal[name]):
            raise ValueError("instrumentation changed " + name)
    return reports
