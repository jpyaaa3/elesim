"""Replay the loaded Stand handover to diagnose batch/single physics differences.

This is a parity check, not an acceptance run. No fitting, alternate scoring,
policy selection or simulator-side state writes occur after the loaded reset
except for the same requested static arm prescription as the batch baseline.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_compound_regression import JOINT, LEG, _slip
else:
    from go2_compound_regression import JOINT, LEG, _slip


def _read(root, key):
    path = root/f"home1-pin-{key}.npz"
    with np.load(path, allow_pickle=False) as z:
        case = json.loads(str(z["case"]))
        if (case["key"] != key[0] or case.get("r_research_arm") or not case.get("repair_home")
                or str(z["fault"])):
            raise ValueError(f"unexpected single trial input {path}")
        n = case["n"]
        rows = z["rows"][n:]
        writes = z["write"][n:]
        begin = int(np.flatnonzero(writes[:, 1])[0])
        if len(rows) != 221 or not (writes[begin:, 1] == 1).all():
            raise ValueError("not a complete position handover")
        return dict(name=key, begin=begin, rows=rows, targets=writes[begin:, 7:][:, JOINT],
                    heading=float(z["r_heading"]), profile=int(z["r_distances"].argmin()))


def lead_input(bank, profiles, first):
    """Recover the incoming brake effort, before Stand adds its own feedback."""
    age = round((float(bank["start"])-float(bank["lead_begin"]))*100)
    if age != bank["lead_records"].shape[1]-1:
        raise ValueError("expected final lead sample to overlap first Stand sample")
    recorded = bank["lead_records"][profiles, age]
    position, velocity, effort = np.split(recorded, 3, axis=1)
    trim = bank["coeff"][profiles, 2].reshape(-1, 12)[:, JOINT]
    return effort + 45*(position-first[:, 20:32]) + 1.8*(velocity-first[:, 32:44]) + 60*trim


def _stance(trajectory, ref, group):
    label = "forward_80" if group[0]["name"][0] == "W" else "backward_28"
    path = Path(__file__).parent/"home_gait"/(label+"_stand_return.npz")
    with np.load(path, allow_pickle=False) as bank:
        i = [r["profile"] for r in group]
        coeff = bank["coeff"][i]
        if "lead_begin" in bank:
            coeff = coeff[:, 3:]
        settle = None
        if bank.get("settle", False):
            coeff, settle = coeff[:, :-2], coeff[:, -2:]
        if not all(r["begin"] == round(100*float(bank["start"])) for r in group):
            raise ValueError("handover timing changed")
        stand = trajectory(coeff, ref, float(bank["start"]), float(bank["direction"]),
                           bank["feedback"][i], float(bank["blend"]), float(bank["hold_age"]),
                           settle, int(bank.get("front_handoff", 0)))
    start = np.stack([r["rows"][0] for r in group])
    h = np.array([r["heading"] for r in group])
    axis = np.column_stack((np.cos(h), np.sin(h)))
    stand.endpoint = start[:, 1:3]+.48*(start[:, 14:16]*axis).sum(1)[:, None]*axis
    return stand


def _restore(plant, rows):
    robot = plant.robot
    pose = robot.get_qpos().detach().cpu().numpy().copy()
    vel = robot.get_dofs_velocity().detach().cpu().numpy().copy()
    rot = Rotation.from_euler("xyz", rows[:, 4:7], degrees=True)
    pose[:, :3] = rows[:, 1:4]
    pose[:, 3:7] = rot.as_quat()[:, [3, 0, 1, 2]]
    pose[:, np.asarray(plant.legs)+1] = rows[:, 20:32]
    vel[:, :3] = rows[:, 14:17]
    vel[:, 3:6] = rot.apply(rows[:, 17:20])
    vel[:, plant.legs] = rows[:, 32:44]
    robot.set_qpos(pose)
    robot.set_dofs_velocity(vel)
    plant.prescribe()
    sample = plant.sample(plant.capture())
    if abs(sample.omega-rows[:, 17:20]).max() > 1.e-4:
        # Some engines expose free-base generalized rates in body coordinates.
        vel[:, 3:6] = rows[:, 17:20]
        robot.set_dofs_velocity(vel)
        plant.prescribe()
        sample = plant.sample(plant.capture())
    actual = np.column_stack((sample.pos, sample.world_velocity, sample.omega, sample.q, sample.dq))
    expected = np.column_stack((rows[:, 1:4], rows[:, 14:44]))
    np.testing.assert_allclose(actual, expected, atol=1.e-4, rtol=0.)
    np.testing.assert_allclose(sample.feet.reshape(len(rows), 12), rows[:, 44:56], atol=1.e-5)


def replay(plant, trials, trajectory):
    north = [i for i,r in enumerate(trials) if r["name"][0] == "W"]
    south = [i for i,r in enumerate(trials) if r["name"][0] == "S"]
    groups = [(indices, _stance(trajectory, plant.ref, [trials[i] for i in indices]))
              for indices in (north, south)]
    first = np.stack([r["rows"][r["begin"]] for r in trials])
    previous = np.stack([r["rows"][r["begin"]-1, 10:14] for r in trials])
    headings = np.array([r["heading"] for r in trials])
    starts = np.array([r["begin"] for r in trials])
    targets = np.stack([r["targets"][0] for r in trials])
    plant.reset(1.)
    _restore(plant, first)
    kp, kd = plant.ref["kp"], plant.ref["kd"]
    velocities = first[:, 32:44]
    # Backward has no extra feedback at blend zero. Forward does, so the
    # measured PD setpoint already contains its own corrective moment.
    # Reconstruct forward from the final BrakeLead output instead.
    entry = kp*(targets-first[:, 20:32]) - kd*velocities
    path = Path(__file__).parent/"home_gait"/"forward_80_stand_return.npz"
    with np.load(path, allow_pickle=False) as bank:
        entry[north] = lead_input(bank, [trials[i]["profile"] for i in north], first[north])
    if (abs(entry) >= 23.5).any():
        raise ValueError("clipped entry cannot identify requested torque")
    snapshot = np.zeros((len(trials), 221, 59))
    for i, record in enumerate(trials):
        snapshot[i, :record["begin"]] = record["rows"][:record["begin"]]
    applied = np.zeros((len(trials), 220, 12))
    loads = plant.capture()
    for t in range(221-min(starts)):
        plant.prescribe()
        sample = plant.sample(loads)
        if not t:
            sample.loads = first[:, 10:14].copy()
        q, dq = sample.q, sample.dq
        body = np.column_stack((sample.pos, sample.rot.inv().as_quat()[:, [3, 0, 1, 2]],
                                sample.world_velocity))
        ages = starts+t
        lanes = np.flatnonzero(ages <= 220)
        snapshot[lanes, ages[lanes], 1:7] = np.column_stack((sample.pos, np.rad2deg(sample.rpy)))[lanes]
        snapshot[lanes, ages[lanes], 10:56] = np.column_stack((
            sample.loads, sample.world_velocity, sample.omega, q, dq, sample.feet.reshape(-1, 12)))[lanes]
        if ages.min() == 220:
            break
        goal = np.empty_like(q)
        for ids, stand in groups:
            goal[ids], _, _ = stand.goals(.01*ages[ids], q[ids], dq[ids], entry[ids],
                                         sample.feet[ids], sample.loads[ids], body[ids],
                                         headings[ids], previous[ids])
        previous = sample.loads.copy()
        tau = np.clip(kp*(goal-q)-kd*dq, np.clip(23.5*(-1-dq/30), -23.5, 0),
                      np.clip(23.5*(1-dq/30), 0, 23.5))
        target = q+(tau+kd*dq)/kp
        lanes = np.flatnonzero(ages < 220)
        applied[lanes, ages[lanes]] = target[lanes]
        plant.robot.control_dofs_position(target[:, LEG], dofs_idx_local=plant.indices)
        plant.scene.step()
        loads = plant.capture()
    return snapshot, applied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import elesim_sim.robot.go2 as go
    go.__path__.insert(0, str(Path(__file__).parent))
    import go2_flat_ab as ab
    from go2_compound_batch import Plant
    from elesim_sim.robot.go2.home_gait.diagonal import predict
    from elesim_sim.robot.go2.home_gait.straight_stand import StandTrajectory
    cases = ["W-000", "W-120", "W-140"]+[f"S-{i:03d}" for i in range(5)]
    trials = [_read(args.out, key) for key in cases]
    cfg = ab.load_app_config("/opt/elesim/config/config.yaml", mode="remote")
    plant = Plant(ab, cfg, predict)
    snapshot, applied = replay(plant, trials, StandTrajectory)
    for trial, rows, target in zip(trials, snapshot, applied, strict=True):
        start = trial["begin"]
        old = trial["rows"]
        delta = rows[start:]-old[start:]
        print("PARITY", trial["name"], "xy_mm", 1000*np.linalg.norm(delta[:, 1:3], axis=1).max(),
              "yaw_deg", abs(delta[:, 6]).max(), "slip_mm", 1000*_slip(old), 1000*_slip(rows),
              "entry_rad", abs(target[start]-trial["targets"][0]).max(),
              "first_load_n", abs(delta[1, 10:14]).max(), flush=True)
    if plant.attempts:
        raise RuntimeError("unexpected solver access")
    np.savez_compressed(args.out/"home-parity-lead.npz", cases=cases, snapshots=snapshot, targets=applied,
                        begins=[r["begin"] for r in trials])


if __name__ == "__main__":
    main()
