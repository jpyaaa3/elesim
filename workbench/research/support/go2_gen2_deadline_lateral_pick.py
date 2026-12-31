"""Public lateral-turn brake study. Change only a just-selected support transfer."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np


LEGS = ("FL", "FR", "RL", "RR")
STAND = "66f9c60c49e4184efc6c39d67ec5beceabe0044ec46b20a4f0f19790e77e7223"
FINISH = "af056e8933fa303be71daa79974747c1cd3f3e32da483b332de3e0a5cd68582a"


def margin(triangle, point):
    edges = np.roll(triangle, -1, axis=0) - triangle
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    lengths = np.linalg.norm(normals, axis=1)
    area = normals[0] @ (triangle[2] - triangle[0])
    if lengths.min() <= .001 or abs(area) <= 1.e-5:
        return np.nan
    return (np.sign(area) * np.sum(normals * (point - triangle), axis=1) / lengths).min()


def candidates(done, loads):
    return [i for i in range(4) if i not in done and (np.delete(loads, i) > 5.).all()]


def select(old, done, roll, loads, xy):
    if old not in (0, 1) or len(done) not in (1, 2) or roll * (2 * old - 1) < .12:
        return None
    loads, xy = np.asarray(loads, float), np.asarray(xy, float)
    if (not np.isfinite(roll) or not np.isfinite(loads).all() or not np.isfinite(xy).all()
            or loads.min() < 0. or loads[old] <= loads[1-old]):
        return None
    eligible = candidates(done, loads)
    if old not in eligible or len(eligible) < 2:
        return None
    # Recomputing the pressure center *after* removing a foot would always
    # put it inside the triangle. Keep the same point for every candidate.
    center = loads @ xy / loads.sum()
    values = {i: margin(np.delete(xy, i, axis=0), center) for i in eligible}
    if not np.isfinite(list(values.values())).all():
        return None
    new = max(eligible, key=values.__getitem__)
    if values[old] < 0. < values[new]:
        return new, values[old], values[new]
    return None


def lateral(last):
    return last[0] == 0. and abs(last[1]) >= .23 and last[2] != 0.


def command(brake, sample, tau, k, last, age, log):
    if not lateral(last) or not hasattr(brake, "floor_return"):
        return brake.command(sample, tau)
    if "_advance" in vars(brake) or brake.landing_loads is not None:
        raise ValueError("unregistered landing path")
    advance = brake._advance

    def place(s):
        advance(s)
        if brake.leg is None or brake.step != 0:
            return
        old = brake.leg
        roll, loads, feet = s.rpy[0, 0], s.loads[0], s.feet[0]
        decision = select(old, brake.done, roll, loads, feet[:, :2])
        if decision is None:
            return
        new, before, after = decision
        log.append((k, k-age, len(brake.done), old, new, before, after, roll, loads[3-old]))
        brake.leg = new
        brake.lift = feet[new].copy()
        brake.swing_ticks = brake.front_ticks if new < 2 else 12
        brake.phase = "place_" + LEGS[new]

    brake._advance = place
    try:
        return brake.command(sample, tau)
    finally:
        del brake._advance


def check(case, config):
    mode, scenes = config
    if (mode != "lateral-pick" or len(scenes) != 16 or case["scene"] not in scenes
            or case["split"] != "screen" or case.get("gain", 1.) != 1.
            or any(key in case for key in ("ablate", "gen2_terrain", "physical"))
            or any(case.get(key) for key in ("lateral_support", "gen2_loaded_side",
                                              "gen2_landing", "guarded_landing"))):
        raise ValueError("unregistered lateral pick")


def check_finish():
    # The physical worker provides this module outside the overlay inventory.
    import go2_compound_finish
    if sha256(Path(go2_compound_finish.__file__).read_bytes()).hexdigest() != FINISH:
        raise ValueError("unexpected physical finish")


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_release_window as release
    name = Path(__file__).name
    if name in expected or len(entries) != 16 or {r["scene"] for r in entries} != config[1]:
        raise ValueError("unexpected lateral panel or finish")
    for row in entries:
        check(row, config)
    files = expected.copy()
    files[name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    data = files[key].decode()
    release.check_namespace(data, {"cts_pick_probe", "cts_pick_rows"})
    for old, new in (
        ("    roll_log=[]", """    roll_log=[]
    import go2_gen2_deadline_lateral_pick as cts_pick_probe
    cts_pick_probe.check_finish()
    cts_pick_rows=[]"""),
        ("landing = finish.command(sensed,tau) if finish and age>=24 else None",
         "landing = cts_pick_probe.command(finish,sensed,tau,k,last,age,cts_pick_rows) if finish and age>=24 else None"),
        ("    if replay:\n        evidence.update(replay.finish())", """    evidence["cts_pick_log"] = np.asarray(cts_pick_rows,dtype=float).reshape(-1,9)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if data.count(old) != 1:
            raise ValueError("unexpected lateral trial")
        data = data.replace(old, new)
    compile(data, key, "exec")
    files[key] = data.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def footprint(ref, body, obs):
    # Reconstruct the original distance override from position-control entry,
    # independently of the replacement log and its claimed original leg.
    roll, pitch = ref["rpy"][:2]
    yaw = obs[5]
    r, p, y = np.sin([roll, pitch, yaw])
    a, b, c = np.cos([roll, pitch, yaw])
    axes = np.array([[c*b, c*p*r-y*a, c*p*a+y*r], [y*b, y*p*r+c*a, y*p*a-c*r]])
    v, direction = obs[6:8], np.array([c, y])
    extra = min(.03, max(0., v @ direction-.10)*np.sqrt(body[2]/9.81))
    center = body[:2]+np.clip(.08*v, -.025, .025)+direction*extra
    return center + ref["feet"] @ axes.T


def replay(z, ref, *, original=False):
    phase, f, y, x, trace = (z[key] for key in
                            ("robust_phase", "robust_feedback", "robust_targets", "rows", "trace"))
    if (not len(phase) or f.shape != (len(phase), 52) or not np.isfinite(f).all()
            or len(y) != len(f) or len(x) != len(f)+1 or len(trace) != len(f)):
        raise ValueError("bad selection history")
    rows = []
    for t in np.flatnonzero((phase[:-1] == "walk") & (phase[1:] == "decel"))+1:
        if not lateral(trace[t-1, :3]):
            continue
        restart = np.flatnonzero(f[t:, :3].any(1))
        end = t+int(restart[0]) if restart.size else len(phase)
        position = np.flatnonzero(y[t:end, 1])
        if not position.size:
            continue
        start = t + position[0]
        targets = footprint(ref, x[start, 1:4], f[start])
        done = []
        for k in range(start, end):
            if phase[k] == phase[k-1] or not phase[k].startswith("place_"):
                continue
            roll, loads, xy = f[k, 3], f[k, 12:16], f[k, 40:52].reshape(4, 3)[:, :2]
            eligible = candidates(done, loads)
            if not eligible or k < t+24 or (loads < 0.).any():
                raise ValueError("invalid support at selection")
            partner = 3-done[-1] if done else -1
            old = partner if partner in eligible else min(eligible, key=loads.__getitem__)
            span = np.linalg.norm(targets-xy, axis=1)
            far = max(eligible, key=span.__getitem__)
            if done and span[far] > .10 and span[far] > span[old]+.04:
                old = far
            decision = select(old, done, roll, loads, xy)
            leg = old
            if decision is not None:
                rows.append((k, t, len(done), old, *decision, roll, loads[3-old]))
                if not original:
                    leg = decision[0]
            if phase[k] != "place_" + LEGS[leg]:
                raise ValueError(f"unreproduced selection at {k}")
            done.append(leg)
    return np.asarray(rows, dtype=float).reshape(-1, 9)


def verify(case, z, config):
    check(case, config)
    data = (Path(__file__).resolve().parents[3]/"payload/runtime/docker/sim/app/elesim_sim"
            /"robot/go2/home_gait/loaded_stand.npz").read_bytes()
    if sha256(data).hexdigest() != STAND:
        raise ValueError("changed Stand footprint")
    with np.load(BytesIO(data), allow_pickle=False) as ref:
        expected = replay(z, ref)
    log = z["cts_pick_log"]
    if log.shape != expected.shape or not np.allclose(log, expected, rtol=0., atol=1.e-10):
        raise ValueError("lateral decision trace mismatch")


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case, z, config)
    return bare.score(case, z, stand)
