"""Reconstruct physical training updates, option credits and observed signals.

This reader does not execute staged sources or trust counts from a loss log.
It reads numerical parameters without pickle, then reproduces decisions from
sensor samples and recomputes the frozen algorithm's update on those samples.
"""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import (
    branches, checked_path, digest, fingerprint, read, require,
)
from .go2_robust_acceptance_contribution import Training
from .go2_robust_motor import validate_output
from ..experiments.go2_robust_actor import read as parameters
from ..experiments.go2_robust_control import RobustControl, Intervention
from ..experiments.go2_robust_plan import batches, discrete
from ..experiments import go2_robust_binary as binary
from ..experiments import go2_robust_context as context
from ..experiments.go2_robust_context_plan import contextual
from ..experiments.go2_robust_train import episode, gradient


def observed_outputs(z, runner, mode):
    """Evaluate a prepared actor on recorded feedback. No simulated outcomes."""
    obs, servo = z["robust_feedback"], z["robust_targets"]
    sensors = z["rl_sensors"]
    require(sensors.shape == (len(obs), 26), "missing arm sensor history")
    np.testing.assert_array_equal(sensors[:, 0], np.arange(len(servo)))
    phase = z["robust_phase"]
    require(len(phase) == len(obs) == len(servo), "incomplete observation clock")
    clock = z["sensor_timestamp"][:len(obs)] if "sensor_timestamp" in z else None
    if mode == "context":
        expected = clock if clock is not None else np.repeat(sensors[:, 1:2], 4, axis=1)
        require(z["rl_clock"].dtype.kind in "iu" and z["rl_clock"].shape == (len(obs), 4),
                "missing independent sensor clocks")
        np.testing.assert_array_equal(z["rl_clock"], expected)
    for k, row in enumerate(obs):
        rpy = row[None, 3:6]
        s = SimpleNamespace(rpy=rpy, rot=Rotation.from_euler("xyz", rpy).inv(),
                            world_velocity=row[None, 6:9].astype(np.float32),
                            omega=row[None, 9:12], loads=row[None, 12:16].astype(np.float32),
                            q=row[None, 16:28].astype(np.float32), dq=row[None, 28:40].astype(np.float32),
                            feet=row[40:].reshape(1, 4, 3))
        arm = sensors[k, 2:].astype(np.float32)
        runner.actor.observe(k, int(sensors[k, 1]), arm[:12], arm[12:],
                             stamps=None if clock is None else clock[k])
        runner.target(k, s, row[:3], servo[k, 26:38], bool(servo[k, 1]), phase[k])
    return runner.export()


def replay(z, c, path, reference, *, return_estimate=False, repeat=False):
    """Recreate all policy outputs without case id, future stop or raw physics."""
    actor = dict(c["robust"], path=str(path))
    gate = Intervention(c["ablate"], c.get("n",350)) if "ablate" in c else None
    runner = RobustControl(actor, reference, intervention=gate)
    servo = z["robust_targets"]
    if repeat:
        from ..experiments.go2_robust_repeat_plan import RepeatReplay
        require(actor['mode'] == 'context', 'expected transfer policy')
        runner.actor = RepeatReplay(actor)
    estimate = observed_outputs(z, runner, actor["mode"])
    fields = ["rl_options", "robust_targets"]
    if "robust_policy_raw" in z:
        fields.append("robust_policy_raw")
    for field in fields:
        np.testing.assert_allclose(estimate[field], z[field], atol=1.e-9, rtol=1.e-9,
                                   err_msg=field)
    np.testing.assert_array_equal(estimate["rl_index"], z["rl_index"])
    if actor["mode"] == "context":
        np.testing.assert_array_equal(estimate["rl_clock"], z["rl_clock"])
    if return_estimate:
        return estimate
    return float(abs(estimate["robust_targets"]-servo).max(initial=0.))


def delivered(z, case):
    r, arm, x = z["rows"][:-1], z["rl_sensors"], z["robust_feedback"]
    if case["robust"]["mode"] == "context":
        force_phase = np.where(r[:, 56:59].any(axis=1), "walk", "decel")
        phase = np.where(z["write"][:, 1], z["stages"][:-1], force_phase)
        np.testing.assert_array_equal(z["robust_phase"], phase)
    index = np.maximum(0, np.arange(len(r))-case["delay"])
    np.testing.assert_array_equal(index, arm[:, 1])
    h = r[index]
    np.testing.assert_allclose(x[:, 3:6], np.deg2rad(h[:, 4:7]), atol=1.e-11)
    np.testing.assert_array_equal(x[:, 6:9], h[:, 14:17])
    np.testing.assert_array_equal(x[:, 12:], h[:, np.r_[10:14, 20:56]])
    omega = h[:, 17:20]
    if case["gyro_sigma"]:
        noise = np.random.default_rng(case["noise_seed"]).normal(0.,case["gyro_sigma"],(len(h),3))
        np.testing.assert_array_equal(z["domain_gyro_noise"][:-1], noise)
        omega = omega + noise
    np.testing.assert_array_equal(x[:, 9:12], omega)
    columns = [i for i, name in enumerate(z["arm_joint_names"]) if "claw" not in name]
    initial = np.r_[z["arm0"][columns], z["arm_dq0"]]
    np.testing.assert_array_equal(arm[0, 2:], initial)
    if case["dynamic"]:
        extended = np.vstack((initial, np.column_stack((
            z["arm_measured"], z["arm_log"][:, 0, :][:, columns]))))
        np.testing.assert_array_equal(arm[:, 2:], extended[index])
    elif case["robust"]["mode"] == "context":
        source = z["rl_arm_source"]
        require(source.shape == (len(r), 24) and np.isfinite(source).all(),
                "missing static arm source")
        np.testing.assert_array_equal(arm[:, 2:], source[index])
    if case["push"] and len(r) > 100:
        end = min(110, len(r))
        force = z["domain_force"]
        np.testing.assert_array_equal(force[:, 0], np.arange(100, end))
        require(float(z["domain_mass"]) > 0., "missing applied perturbation mass")
        sign = 1 if "Q" in case["key"] else -1
        body = [0., sign*case["push"]*float(z["domain_mass"]), 0.]
        if 'train_push_axis' in case:
            require(case['split'] == 'train' and case['robust']['mode'] == 'context',
                    'unexpected randomized force')
            axes = {'+x': [1, 0, 0], '-x': [-1, 0, 0], '+y': [0, 1, 0], '-y': [0, -1, 0]}
            body = np.array(axes[case['train_push_axis']])*case['push']*float(z['domain_mass'])
        rotated = Rotation.from_euler("xyz", np.deg2rad(r[100:end, 4:7])).apply(body)
        np.testing.assert_allclose(force[:, 1:], rotated, atol=1.e-8)
    elif z["domain_force"].size:
        raise ValueError("Unregistered perturbation")
    validate_output(z, case)


def one(folder):
    plan = folder/"plans"/(folder.name+".json")
    entries = read(plan)
    role = entries[0]["branch"]
    kind, seed = role.split("-")
    require(kind in ("nominal","dr"), "unregistered control family")
    seed = int(seed)
    checkpoint = folder/"plans/initial.npz"
    initial = fingerprint(checkpoint)
    mode = entries[0]["robust"]["mode"]
    loader, calculate, fit = parameters, episode, gradient
    if mode == "context":
        expected = contextual(folder.parent, seed, kind=="dr", initial)
        loader, calculate, fit = context.load, context.credit, context.improve
    elif mode == "binary":
        expected = discrete(folder.parent, seed, kind=="dr", initial)
        loader, calculate, fit = binary.load, binary.credit, binary.improve
    else:
        expected = batches(seed, kind=="dr", initial)
    require(entries == expected, "unregistered environments or exploration")
    w, v, step = loader(checkpoint, initial)
    require(not step and not w.any() and not v.any(), "initial state")
    files = {}
    def keep(p):
        files[str(p.relative_to(folder.parent))] = fingerprint(p)
    for p in (plan, checkpoint, folder/"checks/inputs.sha256", folder/"results"/(role+".json")):
        keep(p)
    src = {p.name:fingerprint(p) for p in (folder/"src").glob("*.py")}
    if mode == "context":
        for name in ("compound_domains", "robust_context", "robust_train", "robust_actor", "robust_control",
                     "robust_reward", "robust_binary", "robust_routes", "compound_trial",
                     "compound_finish", "repair_finish"):
            filename = "go2_"+name+".py"
            active = Path(__file__).resolve().parents[1]/"experiments"/filename
            require(src[filename] == fingerprint(active), "training source differs from auditor "+filename)
            keep(folder/"src"/filename)
        keep(folder.parent/"jg05/plans/jg05.json")
    ref = folder/"src/home_gait/loaded_stand.npz"
    keep(ref)
    with np.load(ref, allow_pickle=False) as base:
        reference = base["feet"]
    timeline = read(folder/"results"/(role+".json"))
    blocks = sorted({c["train_block"] for c in entries})
    require(len(timeline)==len(blocks), "missing update")
    measures = []
    steps = 0
    discard = []
    for j, row in enumerate(timeline):
        remaining = row["steps"]
        cases = [c for c in entries if c["train_block"]==j]
        require(row["batch"]==j and fingerprint(plan)==row["plan_hash"]
                and fingerprint(checkpoint)==row["from_sha256"]
                and remaining==cases[0]["train_budget"], "update chronology")
        batch = []
        for i, trial in enumerate(row["trajectories"]):
            source = cases[i]
            require(trial["name"]==source["name"] and remaining>0, "unregistered trial")
            file = checked_path(folder, "results/"+source["name"]+".npz", trial["sha256"])
            credit = file.with_suffix(".credit.npz")
            keep(file)
            keep(credit)
            with np.load(file, allow_pickle=False) as z:
                raw = dict(z)
            c = json.loads(str(raw["case"]))
            expected = dict(source, boot=True, training_limit=min(remaining,source["n"]+source.get("tail",220)))
            expected["robust"] = dict(source["robust"], sha256=fingerprint(checkpoint),
                                      path="/out/"+checkpoint.name if j else "/trial/plans/initial.npz")
            require(c == expected and str(raw["plan_hash"]) == row["plan_hash"], "training plan")
            delivered(raw, c)
            err = replay(raw, c, checkpoint, reference)
            data = calculate(raw, w, v)
            with np.load(credit, allow_pickle=False) as stored:
                require(set(data)==set(stored.files), "missing option labels")
                for k in data:
                    if np.asarray(data[k]).dtype.kind in "USiub":
                        np.testing.assert_array_equal(data[k], stored[k])
                    else:
                        np.testing.assert_allclose(data[k], stored[k], atol=1.e-9, rtol=1.e-9)
            length = len(data["reward"])
            require(length==trial["steps"] and trial["options"]==len(raw["rl_options"])
                    and str(raw["fault"])==trial["fault"] and 0<length<=c["training_limit"],
                    "executed budget")
            require(trial["budget_cut"] is (not trial["fault"] and length < c["n"]+c.get("tail", 220))
                    and np.isclose(trial["reward"], data["reward"].sum(), atol=1.e-9, rtol=1.e-9),
                    "wrong training return or termination")
            remaining -= length
            steps += length
            batch.append((c, data))
            measures.append(dict(case=c["name"], steps=length, choices=len(raw["rl_options"]),
                                 replay_error=err, fault=str(raw["fault"]),
                                 peak=data.get("residual_peak",0.), limited=data.get("limited",0.)))
        require(remaining==0, "unspent training steps")
        if mode == "context":
            _, reasons = context.matched(batch)
            for record, (case, data), reason in zip(measures[-len(batch):], batch, reasons, strict=True):
                spec = case["robust"]
                record.update(command=case["key"], channel=spec["explore"],
                              occurrence=spec["occurrence"], reserve=case["train_reserve"],
                              target=context.target_name(spec), window=spec.get("window"),
                              used=not reason, discard_reason=reason)
                if not data["empty"]:
                    opt = data["options"][int(data["experiment"][0])]
                    record["head"] = context.head(int(opt[1]), opt[7:])
                    record.update(chosen=int(opt[0]), phase=str(data["phase"]))
                if reason:
                    discard.append(reason)
        else:
            discard.extend("short_budget_without_action" for _, d in batch if d["empty"])
        a, b, stats = fit(batch, w, v)
        np.testing.assert_allclose(stats, row["statistics"], atol=1.e-9, rtol=1.e-9)
        if mode == "context":
            require(row["coverage"] == context.coverage(cases, batch, stats),
                    "wrong or missing decision coverage")
        checkpoint = folder/"results"/f"{role}-v{j+1}.npz"
        keep(checkpoint)
        w, v, step = loader(checkpoint, row["to_sha256"])
        require(step==j+1, "skipped update")
        np.testing.assert_allclose(a,w,atol=1.e-9,rtol=1.e-9)
        np.testing.assert_allclose(b,v,atol=1.e-9,rtol=1.e-9)
    require(w.any() and v.any(), "policy never changed")
    result = Training(seed, kind=="dr", False, steps, len(blocks), step,
                      len(measures)-len(discard), len(discard), tuple(sorted(set(discard))), initial, digest(src),
                      fingerprint(checkpoint))
    return role, result, measures, files


def verify_training(ctx):
    from .go2_robust_acceptance import Evidence
    files, training, rows = {}, {}, {}
    mapping = ctx.freeze["training"]
    require(set(mapping)==set(branches(ctx.plan)), "training evidence not bound to each seed")
    for role, job in mapping.items():
        require(Path(job).name == job and job not in ("", ".", ".."), "invalid evidence path")
        label, stats, data, source = one(ctx.root/job)
        require(label == role and all(ctx.freeze["files"][f]==h for f,h in source.items()),
                "training evidence not in freeze")
        files.update(source)
        training[role] = stats
        rows[role] = dict(summary=asdict(stats), trajectories=data)
        if any("used" in sample for sample in data):
            log = read(ctx.root/job/"results"/(label+".json"))
            rows[role]["coverage"] = [update["coverage"] for update in log]
    return Evidence(True, files, rows), training


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    role, stats, data, files = one(parser.parse_args().folder)
    print(json.dumps(dict(role=role, stats=asdict(stats), trials=data, files=files),
                     allow_nan=False, indent=2))
