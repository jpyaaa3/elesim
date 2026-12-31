"""CPU replay fixtures. No worker or evaluation data is required."""
from copy import deepcopy
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_varied_audit as audit
from workbench.research.experiments import go2_robust_context as context
from workbench.research.experiments.go2_robust_control import RobustControl
from workbench.research.experiments.go2_robust_plan import SEEDS
from workbench.research.experiments.go2_robust_varied_plan import varied
from workbench.tests.research.experiments.test_go2_robust_context_plan import development, INITIAL
from workbench.tests.research.experiments.test_go2_robust_control import sample
from workbench.tests.research.support.registered_arm import replay_registered_arm


def _plans(tmp_path, seed, dr):
    path = tmp_path/"jg05/plans/jg05.json"
    path.parent.mkdir(parents=True)
    data = development()
    with replay_registered_arm():
        cert = audit.physics.arm_certificate()
    for item in data:
        item["arm_certificate"] = cert
    path.write_text(json.dumps(data))
    return varied(tmp_path, seed, dr, INITIAL)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("dr", [True, False])
def test_both_registered_branches(tmp_path, seed, dr):
    plan = _plans(tmp_path, seed, dr)
    entries = json.loads(json.dumps(plan))
    role, value, mode, blocks = audit._registration(entries, plan, INITIAL)
    assert role == plan[0]["branch"] and value == seed and mode == dr
    assert [len(b) for b in blocks] == [240, 192]
    entries[-1]["noise_seed"] += 1
    with pytest.raises(ValueError, match="unregistered"):
        audit._registration(entries, plan, INITIAL)
    with pytest.raises(ValueError, match="unmatched"):
        audit._registration(entries, entries, INITIAL)


def test_e2_requires_moving_arm_measurements(tmp_path):
    entries = _plans(tmp_path, SEEDS[0], True)
    for c in entries:
        if c["family"] == 2:
            del c["arm_diagnostics"]
    with pytest.raises(ValueError, match="arm diagnostics"):
        audit._registration(entries, entries, INITIAL)


def _small_plan(initial):
    entries = []
    for j, channel in enumerate((1, 3)):
        spec = dict(mode="context", path=audit._INITIAL, sha256=initial,
                    occurrence=0, noise=10+j, explore=channel)
        physical = dict(upper_mass_kg=4.5, com_mm=[0., 0.], terrain={"kind":"flat"},
                        leg_gain=[1.]*4, foot_friction=[.8]*4,
                        delay_ticks={k:[[0, 0]] for k in ("joints","loads","arm","imu")})
        row = dict(n=50, tail=220, key="WE", branch="nominal-7", train_slot=0,
                   train_reserve=False, train_block=j, train_budget=540, split="train",
                   path="D2", suite="E1", group="H", family=7, dynamic=False, pose="home",
                   cmd=[.8, 0., -.8], switch=[], events=[], physical=physical, delay=0,
                   gyro_sigma=0., gain=1., mu=1., event_stop={"mode":"transfer"},
                   guarded_landing=True, command_history=True)
        row.update(audit.physics._hashes(row))
        for sign in (1, -1):
            entries.append(dict(row, name=f"nominal-7-b{j}-p0-s{int(sign>0)}",
                                robust=dict(spec, sign=sign)))
    return entries


def _packet(case, checkpoint, plan_hash):
    """A fixed signal isolates the policy, history and credit calculation."""
    servo = RobustControl(dict(case["robust"], path=str(checkpoint)), sample().feet[0])
    routes = audit.sensors.CommandHistory(False)
    s = sample()
    s.omega[0, 2] = .1
    s.world_velocity[0, 0] = .5
    r = np.zeros((271, 59))
    r[:, 0] = np.arange(len(r))
    r[:, 1] = np.minimum(50, r[:, 0])*.008
    r[:, 10:14] = 49.
    r[51:, 9] = 1.
    r[:50, 56:] = case["cmd"]
    for k, u in enumerate(r[:, 56:]):
        routes.update(k, u, k)
        if k == len(r)-1:
            break
        phase = "walk" if k < 50 else "decel" if k < 76 else "hold"
        servo.actor.observe(k, k, np.zeros(12), np.zeros(12), stamps=[k]*4)
        servo.target(k, s, u, np.zeros(12), k >= 76, phase)
    z = servo.export()
    write = np.zeros((270, 19))
    write[:, 0] = 1.
    write[76:, 1] = 1.
    write[:, 7:] = z["robust_targets"][:, 38:]
    z.update(rows=r, knee_z=np.full((271, 4), .2), boot=True, prep=np.zeros(5), attempts=[],
             fault="", case=json.dumps(case), plan_hash=plan_hash, write=write,
             arm_joint_names=[*audit.sensors._HINGES, *sorted(audit.sensors._CLAWS)],
             arm0=np.zeros(14), arm_dq0=np.zeros(12), arm_log=[], arm_measured=np.zeros((270, 12)),
             sensor_timestamp=np.repeat(np.arange(271)[:, None], 4, axis=1),
             e2_arm_truth=np.zeros((271, 24)), e2_arm_sensed=np.zeros((271, 24)),
             route_log=routes.log, landing_log=np.empty((0, 11)), stages=np.full(271, "hold"),
             boundary=np.zeros(3), source=np.tile([2, 0, -1, -1, -1, 0, 0], (270, 1)))
    return z


def _fixture(path):
    for sub in ("src/home_gait", "results", "plans", "checks"):
        (path/sub).mkdir(parents=True)
    for module in audit._SOURCES:
        file = "go2_"+module+".py"
        src = Path(audit.__file__).resolve().parents[1]/"experiments"/file
        copyfile(src, path/"src"/file)
    np.savez(path/"src/home_gait/loaded_stand.npz", feet=sample().feet[0])
    checkpoint = path/"plans/initial.npz"
    w = v = np.zeros(context.SHAPE)
    h = context.save(checkpoint, w, v)
    plan = _small_plan(h)
    p = path/"plans"/(path.name+".json")
    p.write_text(json.dumps(plan))
    plan_hash = audit.fingerprint(p)
    manifest = "".join(f"{audit.fingerprint(f)}  {f.relative_to(path)}\n"
                       for f in path.rglob("*") if f.is_file())
    (path/"checks/inputs.sha256").write_text(manifest)
    log = []
    for j in range(2):
        batch, records = [], []
        cases = plan[2*j:2*j+2]
        for source in cases:
            spec = dict(source["robust"], sha256=h, path="/out/"+checkpoint.name if j else audit._INITIAL)
            c = dict(source, robust=spec, boot=True, training_limit=270)
            z = _packet(c, checkpoint, plan_hash)
            file = path/"results"/(c["name"]+".npz")
            np.savez(file, **z)
            data = context.credit(z, w, v)
            np.savez(file.with_suffix(".credit.npz"), **data)
            records.append(dict(name=c["name"], sha256=audit.fingerprint(file), steps=270,
                                options=len(z["rl_options"]), reward=data["reward"].sum(),
                                fault="", budget_cut=False))
            batch.append((c, data))
        w, v, stats = context.improve(batch, w, v)
        checkpoint = path/"results"/f"nominal-7-v{j+1}.npz"
        old, h = h, context.save(checkpoint, w, v, j+1)
        log.append(dict(batch=j, steps=540, trajectories=records, plan_hash=plan_hash,
                        from_sha256=old, to_sha256=h, statistics=stats.tolist(),
                        coverage=context.coverage(cases, batch, stats)))
    summary = path/"results/nominal-7.json"
    summary.write_text(json.dumps(log))
    return plan, log, summary


def test_replays_actor_and_both_updates(tmp_path, monkeypatch):
    folder = tmp_path/"synthetic"
    plan, log, summary = _fixture(folder)
    # Unit fixture has no real contact, torque or material measurements.
    monkeypatch.setattr(audit.sensors, "domain_checks", lambda z, c: ({}, [(270, "missing")]))
    role, stats, rows, files = audit.one(folder, plan)
    assert role == "nominal-7" and stats.steps == 1080 and stats.valid == 4
    assert stats.updates == 2 and stats.actor == files["synthetic/results/nominal-7-v2.npz"]
    assert all(row["issues"] == [(270, "missing")] and row["used"]
               and row["motor"] >= row["chosen"] for row in rows)
    for key, value in (("steps", 539), ("from_sha256", "f"*64), ("coverage", {})):
        changed = deepcopy(log)
        changed[0][key] = value
        summary.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="chronology|coverage"):
            audit.one(folder, plan)
    changed = deepcopy(log)
    changed[0]["trajectories"][0]["budget_cut"] = True
    summary.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="termination"):
        audit.one(folder, plan)
    summary.write_text(json.dumps(log))
    credit = folder/"results"/(plan[0]["name"]+".credit.npz")
    with np.load(credit, allow_pickle=False) as z:
        fields = dict(z)
    fields["reward"][2] += 1.
    np.savez(credit, **fields)
    with pytest.raises(ValueError, match="reward"):
        audit.one(folder, plan)
    (folder/"src/home_gait/loaded_stand.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        audit.one(folder, plan)
