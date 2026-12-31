"""Replay the two open development seeds and verify the optional final toe probe.

Review the original approach residual on recorded states with --replay.
No simulation, held-out files, or staged Python imports are required.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import reference, rescore
from .go2_robust_training_audit import delivered
from ..experiments.go2_compound_finish import LoadedFinish
from ..experiments.go2_floor_return import FloorReturn
from ..experiments.go2_repair_finish import RepairFinish
from ..experiments.go2_robust_approach import ApproachProbe
from ..experiments.go2_robust_binary import SCALE
from ..experiments.go2_robust_control import LEG_ORDER, Intervention, RobustControl, landing_basis
from ..experiments.go2_robust_routes import LandingLoads
from ..experiments.go2_timed_settle import TimedSettle


SOURCES = {
    "ca01": ("ct01", "75019357b866935e18280b981e166fe27756049b730b294d6e8ec4885806b1f5",
             "dceba2a60dcb24c6367383e88d9dacb15064e48efe9a726db6cd3330e1ff458b"),
    "ca02": ("ct03", "56e8b594d3e99dde6a51379f9c562ac1ca34131632fc441471ebb8ce1643d65e",
             "c5504b5fbbe5b1ae204aec53bf7e213c731a0585cd44b45ee47fb0e02ce7eaad"),
}
STAND = "66f9c60c49e4184efc6c39d67ec5beceabe0044ec46b20a4f0f19790e77e7223"
PLAN = "53fbb1f9b6ef3b5d09884be9f3d1b8e3ad5f766f86611173715138d9394582f8"
APPROACH = "91a053e6df2c0b49b0b4b945c8d7f6195bf3d45a2033d98de0732d69a60cab09"
RUNNER = "b6e3e7bae2d5ee37ca2e99302b00fb921bc7757afa94defd94775074b1102f0b"


def _sources(root, compare=False):
    for batch, (policy, plan, output) in SOURCES.items():
        folder = root/batch
        manifest = checked_path(folder, "logs/"+batch+".outputs", output)
        hashes = {name: h for h, name in (s.split() for s in manifest.read_text().splitlines())}
        for case in read(checked_path(folder, "plans/"+batch+".json", plan)):
            dr = case["name"].endswith("-"+policy)
            if not dr and not (compare and case["key"] == "SE"):
                continue
            filename = "results/"+case["name"]+".npz"
            yield case, checked_path(folder, filename, hashes[filename]), dr


def registered(root):
    """Twelve pre-existing DR profiles. Keep the original policy in both arms."""
    return [dict(c, name=c["name"]+suffix, approach_probe=on)
            for c, _, _ in _sources(root)
            for suffix, on in (("-control", False), ("-approach", True))]


def _load(file):
    with np.load(file, allow_pickle=False) as z:
        return dict(z)


def foot_center(q):
    """Forward kinematics from leg-major angles with the actual link offset."""
    q = np.asarray(q)
    h, t, c = np.moveaxis(q.reshape(*q.shape[:-1], 4, 3), -1, 0)
    depth = .213*(np.cos(t)+np.cos(t+c))-.002*np.sin(t+c)
    side = np.array([1., -1., 1., -1.])
    x = .1934*np.array([1., 1., -1., -1.])-.213*(np.sin(t)+np.sin(t+c))-.002*np.cos(t+c)
    y = .0465*side+.0955*side*np.cos(h)+depth*np.sin(h)
    return np.stack((x, y, .0955*side*np.sin(h)-depth*np.cos(h)), axis=-1)


def _observation(z, k):
    row = z["robust_feedback"][k]
    rpy = row[None, 3:6]
    return SimpleNamespace(
        rpy=rpy, rot=Rotation.from_euler("xyz", rpy).inv(),
        pos=z["domain_sensed"][k:k+1, :3].astype(np.float32),
        world_velocity=row[None, 6:9].astype(np.float32), omega=row[None, 9:12],
        loads=row[None, 12:16].astype(np.float32), q=row[None, 16:28].astype(np.float32),
        dq=row[None, 28:40].astype(np.float32), feet=row[40:].reshape(1, 4, 3))


def reconstruct(z, case, stand, weights, dry=False):
    """Recompute the base landing, all actor choices and the probe from sensors."""
    n = case["n"]
    delivered(z, case)
    np.testing.assert_array_equal(z["domain_sensed"][:-1, :3], z["rows"][z["rl_clock"][:, 0], 1:4])
    np.testing.assert_array_equal(z["rl_clock"], np.repeat(z["rl_sensors"][:, 1:2], 4, axis=1))
    c = dict(case, robust=dict(case["robust"], path=str(weights)))
    gate = Intervention(c["ablate"], n) if "ablate" in c else None
    control = RobustControl(c["robust"], stand["feet"], intervention=gate)
    if "approach_probe" in c:
        control.actor = ApproachProbe(c)
    x, y, _ = z["robust_feedback"][n-1, :3]
    require(x < 0 or (x == 0 and abs(y) >= c["lateral_limit"]), "unexpected reference brake")
    finish = (RepairFinish(stand, z["stand"], c["reverse_stop"]) if x < 0
              else LoadedFinish(stand, z["stand"]))
    finish.landing_loads = LandingLoads(impact_decay=True)
    timed = None
    if z["route_log"][n, 4]:
        timed = TimedSettle()
        finish.floor_return = FloorReturn()
    error = 0.
    for k, row in enumerate(z["robust_feedback"]):
        s = _observation(z, k)
        sensor = z["rl_sensors"][k]
        arm = sensor[2:].astype(np.float32)
        control.actor.observe(k, int(sensor[1]), arm[:12], arm[12:])
        target = z["robust_targets"][k]
        if k >= n+24:
            finish.landing_loads.observe(k, z["rl_clock"][k, 1], s.loads[0])
            goal = finish.command(s, z["trace"][k, 15:27])
            require((goal is not None) == bool(target[1]), "servo mode mismatch")
            if goal is not None:
                if timed:
                    goal = timed.apply(finish, s, goal)
                error = max(error, float(np.max(abs(goal-target[26:38]))))
                require(finish.phase == z["robust_phase"][k], "wrong brake phase")
                if "approach_probe" in c:
                    control.actor.landing(finish)
        control.target(k, s, row[:3], target[26:38], bool(target[1]), z["robust_phase"][k])
    require(error < 1.e-9, "different unloaded or supporting command")
    np.testing.assert_allclose(finish.landing_loads.log, z["landing_log"], atol=1.e-9, rtol=0.)
    estimate = control.export()
    for field in ("rl_options", "rl_index", "rl_clock", "robust_targets", "robust_policy_raw",
                  "approach_base", "approach_log"):
        if field.startswith("approach") and (dry or "approach_probe" not in c):
            continue
        if dry and c.get("approach_probe") and field.startswith("robust"):
            continue
        np.testing.assert_allclose(estimate[field], z[field], atol=1.e-9, rtol=1.e-9, err_msg=field)
    if "approach_probe" in c:
        base = estimate["approach_base"]
        if dry:
            np.testing.assert_allclose(base, z["robust_policy_raw"][::2], atol=1.e-9, rtol=1.e-9)
        request = base.copy()
        for row in estimate["approach_log"]:
            if c["approach_probe"]:
                request[int(row[0])//2, int(row[2])::4] += row[-3:]
        np.testing.assert_allclose(request, estimate["robust_policy_raw"][::2], atol=1.e-12)
    return finish, estimate, error


def bounded_trace(raw):
    result = []
    delta = np.zeros(12)
    for desired in raw[::2]:
        delta = np.clip(np.clip(desired, -.04, .04), delta-.01, delta+.01)
        result.append(delta)
    return np.repeat(np.asarray(result), 2, axis=0)[:len(raw)]


def placement(z, ref, finish, n):
    """Compare the fourth choice with both binary settings on identical data."""
    r, t, p, options = (z[key] for key in ("rows", "robust_targets", "robust_phase", "rl_options"))
    rot = Rotation.from_euler("xyz", r[:, 4:7], degrees=True).inv()
    feet = r[:, 44:56].reshape(-1, 4, 3)
    body = np.einsum("tij,tfj->tfi", rot.as_matrix(), feet-r[:, None, 1:4])
    fk_error = float(abs(foot_center(r[:, 20:32][:, LEG_ORDER])-body).max())
    require(fk_error < 1.e-6, "wrong toe origin or joint order")
    err = 1000*(body[:, :, :2]-ref["feet"][:, :2])
    final = [v for v in z["landing_log"] if v[7] and v[4] and int(v[5]).bit_count() == 3]
    if not final:
        return dict(final_swing=False, fk_error_m=fk_error)
    last, = final
    start, leg = int(last[0])-1, int(last[3])
    end = start+int(np.flatnonzero(p[start:] != p[start])[0])
    td = int(np.flatnonzero(r[:, 10+leg] <= 5.)[-1])+1
    axes = Rotation.from_euler("xyz", finish.level).inv()
    offset = 1000*axes.apply(feet[:, leg]-finish.targets[leg])
    row = dict(final_swing=True, leg=leg, start=start-n, end=end-n, td=td-n, fk_error_m=fk_error,
               old_choice=options[options[:, 1] >= 3, :4].tolist(),
               start_roll_deg=float(r[start-2, 4]), start_xy_mm=err[start-2, leg].tolist(),
               td_body_xy_mm=err[td, leg].tolist(), td_world_xy_mm=offset[td, :2].tolist(),
               xy121_mm=err[n+121].tolist(), world121_mm=offset[n+121, :2].tolist(),
               norm121_mm=np.linalg.norm(err[n+121], axis=1).tolist())
    if (p[start] != "place_FL" or not (options[:, 1] == 4).any()
            or "ablate" in json.loads(str(z["case"]))):
        return row
    isolated = {}
    for ch in (4, 5, 6):
        before = t[:, 2:14].copy()
        after = before.copy()
        for k in range(start+1, len(p)):
            if k % 2 or z["rl_index"][k//2, ch] < 0:
                continue
            idx = z["rl_index"][k//2, ch]
            basis = SCALE[ch]*landing_basis(_observation(z, k), p[k], finish.ref["feet"])[int(ch == 6)]
            before[k] -= options[idx, 2]*basis
            after[k] = before[k]+basis
        change = (bounded_trace(after)-bounded_trace(before))[:, LEG_ORDER]
        at = np.flatnonzero(abs(change).max(axis=1) > 1.e-10)
        first = int(at[0]) if at.size else None
        metrics = dict(ticks=(at-n).tolist(), fl_peak_mrad=float(1000*abs(change[:, :3]).max()),
                       others_peak_mrad=float(1000*abs(change[:, 3:]).max()))
        if first is not None:
            goal = t[:, 26:38]+bounded_trace(before)[:, LEG_ORDER]
            delta = 1000*(foot_center(goal[at]+change[at])-foot_center(goal[at]))
            metrics.update(fl_first_xyz_mm=delta[0, 0].tolist(),
                           fl_min_xy_mm=delta[:, 0, :2].min(axis=0).tolist(),
                           fl_max_xy_mm=delta[:, 0, :2].max(axis=0).tolist())
        isolated[str(ch)] = metrics
    row["isolated"] = isolated
    return row


def _facts(z, case, stand, finish, estimate, error, source):
    """Use undelayed positions and force only for the post hoc diagnosis."""
    n = case["n"]
    result = placement(z, reference(z, case, stand), finish, n)
    result.update(name=case["name"], original=fingerprint(source), motor_error_rad=error)
    if "approach_probe" not in case:
        return result
    log = estimate["approach_log"]
    require(len(log) <= 1, "multiple final flight pulses")
    action = estimate["robust_targets"][:, 14:26]
    original = np.repeat(estimate["approach_base"], 2, axis=0)[:len(action)]
    delta = (action-bounded_trace(original))[:, LEG_ORDER]
    changed = np.flatnonzero(abs(delta).max(axis=1) > 1.e-10)
    result["approach_ticks"] = (changed-n).tolist()
    result["approach_log"] = log.tolist()
    if not (len(log) and case["approach_probe"]):
        require(not changed.size, "unregistered placement")
        return result
    row, = log
    k, stamp, leg, step, duration = map(int, row[:5])
    r = z["rows"]
    require(k % 2 == 0 and 3 <= duration-step <= 4 and 2*step > duration
            and np.array_equal(changed, [k, k+1]), "unbounded flight update")
    np.testing.assert_array_equal(z["rl_clock"][k-1:k+1, 1], [stamp-1, stamp])
    np.testing.assert_array_equal(z["rl_clock"][k, [0, 3]], [stamp, stamp])
    expected = np.zeros((2, 12))
    expected[:, 3*leg:3*leg+3] = row[-3:]
    np.testing.assert_allclose(delta[k:k+2], expected, atol=1.e-10, rtol=0)
    require(np.max(abs(expected)) <= .0100000001, "pulse exceeds one update")
    force = r[stamp-1:stamp+1, 10+leg]
    np.testing.assert_array_equal(force[::-1], row[6:8])
    feet = r[stamp-1:stamp+1, 44:56].reshape(2, 4, 3)
    gap = feet[:, leg, 2]-np.median(np.delete(feet[:, :, 2], leg, axis=1), axis=1)
    require(force.max() <= 5. and gap[1] > max(.005, gap[0])
            and np.count_nonzero(r[stamp, 10:14] > 5.) >= 2, "no confirmed airborne toe")
    np.testing.assert_allclose(gap[1], row[5], atol=1.e-10)
    target = finish.targets[leg, :2]
    remaining = target-feet[-1, leg, :2]
    velocity = feet[1, leg, :2]-feet[0, leg, :2]
    miss = remaining-velocity*(k-stamp+duration-step-1)
    np.testing.assert_allclose(np.r_[target, miss], row[8:12], atol=1.e-10)
    require(miss @ row[12:14] > 0 and abs(row[14]) < 1.e-10, "wrong flight direction")
    q = r[changed, 20:32][:, LEG_ORDER]
    shifted = foot_center(q+expected)[:, leg]-foot_center(q)[:, leg]
    pose = Rotation.from_euler("xyz", r[changed, 4:7], degrees=True)
    travel = pose.apply(shifted)
    error_xy = target-r[changed, 44+leg*3:46+leg*3]
    result.update(
        actual_airborne=bool(np.max(r[changed, 10+leg]) <= 5.),
        heading_towards_goal=bool(np.all((travel[:, :2]*error_xy).sum(1) > 0.)),
        observed_load_N=r[changed, 10+leg].tolist(),
        linearized_fk_mm=(shifted*1000).tolist(),
        goal_fk_mm=(1000*(foot_center(estimate["robust_targets"][changed, 38:])-
                          foot_center(estimate["robust_targets"][changed, 38:]-expected))[:, leg]).tolist(),
    )
    return result


def _baseline(case, path):
    z = _load(path)
    require(json.loads(str(z["case"])) == case and
            str(z["plan_hash"]) == SOURCES[case["name"][:4]][1], "wrong original case")
    return z


def _native_gain(z, case, stand):
    """Measure the largest existing swing lead in isolation at the saved states."""
    brake = RepairFinish(stand, z["stand"], dict(case["reverse_stop"], landing_gain=.7))
    brake.landing_loads = LandingLoads(impact_decay=True)
    # FloorReturn and TimedSettle do not enter a placement before contact.
    change = []
    n = case["n"]
    for k in range(n+24, len(z["write"])):
        s = _observation(z, k)
        brake.landing_loads.observe(k, z["rl_clock"][k, 1], s.loads[0])
        goal = brake.command(s, z["trace"][k, 15:27])
        if len(brake.done) == 4:
            break
        if len(brake.done) == 3 and brake.leg == 0:
            magnitude = float(abs(goal-z["robust_targets"][k, 26:38]).max())
            if magnitude > 1.e-9:
                change.append([k-n, 1000*magnitude, float(z["rows"][k, 10])])
    return change


def review(root):
    """Compare both SE cases and all original three-way branches."""
    results = []
    for case, path, _ in _sources(root, compare=True):
        if case["key"] != "SE":
            continue
        folder = path.parents[1]
        stand = _load(checked_path(folder, "src/home_gait/loaded_stand.npz", STAND))
        spec = case["robust"]
        weights = checked_path(folder, "plans/"+Path(spec["path"]).name, spec["sha256"])
        z = _baseline(case, path)
        f, estimate, error = reconstruct(z, case, stand, weights)
        row = _facts(z, case, stand, f, estimate, error, path)
        row["native_max_tick_mrad_load"] = _native_gain(z, case, stand)
        row["score"] = rescore(path, case, stand, "off" if "ablate" in case else "candidate")
        results.append(row)
    return results


def probe(folder, dry=False):
    """Audit the frozen AP01 experiment or replay its branches on CA01 and CA02."""
    cases = read(checked_path(folder, "plans/ap01.json", PLAN))
    require(cases == registered(folder.parent), "registration differs from the original 12 pairs")
    prior = {c["name"]: (c, path) for c, path, _ in _sources(folder.parent)}
    checked_path(folder, "src/go2_compound_trial.py", RUNNER)
    checked_path(folder, "src/go2_robust_approach.py", APPROACH)
    source = Path(__file__).resolve().parents[1]/"experiments"
    require(fingerprint(source/"go2_robust_approach.py") == APPROACH, "changed replay module")
    for module in ("go2_compound_finish", "go2_repair_finish", "go2_timed_settle",
                   "go2_floor_return", "go2_arm_settle", "go2_robust_control",
                   "go2_robust_actor", "go2_robust_binary", "go2_robust_context",
                   "go2_robust_routes"):
        expected = fingerprint(folder.parent/"ca02"/"src"/(module+".py"))
        checked_path(folder, "src/"+module+".py", expected)
        require(fingerprint(source/(module+".py")) == expected, "changed replay "+module)
    stand = _load(checked_path(folder, "src/home_gait/loaded_stand.npz", STAND))
    results = []
    for case in cases:
        parent, src = prior[case["name"].rsplit("-", 1)[0]]
        old = _baseline(parent, src)
        spec = case["robust"]
        weights = checked_path(folder, "plans/"+Path(spec["path"]).name, spec["sha256"])
        file = folder/"results"/(case["name"]+".npz")
        z = old if dry else _load(file)
        if not dry:
            require(str(z["plan_hash"]) == PLAN and json.loads(str(z["case"])) == case,
                    "trial identity mismatch")
        f, estimate, error = reconstruct(z, case, stand, weights, dry=dry)
        row = _facts(z, case, stand, f, estimate, error, src)
        if not dry:
            row.update(sha256=fingerprint(file), score=rescore(file, case, stand, "candidate"))
            if row["approach_ticks"]:
                k = case["n"]+row["approach_ticks"][0]
                require(row["leg"] == int(z["approach_log"][0, 2])
                        and row["start"] < k-case["n"] < row["td"],
                        "unexpected flight event in registered pairs")
                for key in ("rows", "write"):
                    first = k+int(key == "rows")
                    np.testing.assert_array_equal(z[key][:first], old[key][:first])
                    require(np.any(z[key][first] != old[key][first]), "no "+key+" effect")
                impulse = np.zeros((4, 3))
                impulse[row["leg"]] = z["approach_log"][0, -3:]
                np.testing.assert_allclose(z["write"][k, 7:]-old["write"][k, 7:],
                                           impulse.ravel(), atol=1.e-10, rtol=0.)
            else:
                for key in ("rows", "write", "stages", "fault", "landing_log", "robust_targets"):
                    np.testing.assert_array_equal(z[key], old[key])
        results.append(row)
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="read the original SE trials at root")
    mode.add_argument("--dry", action="store_true", help="replay both AP01 branches at old states")
    args = parser.parse_args()
    output = review(args.folder) if args.replay else probe(args.folder, args.dry)
    print(json.dumps(output, indent=2, allow_nan=False))
