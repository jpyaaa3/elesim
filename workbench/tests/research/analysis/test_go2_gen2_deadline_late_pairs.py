"""Synthetic public motor clocks and queue manifests for the 1186 comparison."""
from contextlib import nullcontext
from hashlib import sha256
import json
import sys

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_late_pairs as late


SCENES = {f"s{i}" for i in range(32)}
TRIGGER = 266


def sample(active, restart=False, leg=2):
    k, n = TRIGGER, TRIGGER + 5
    case = dict(split="screen", scene="s0", n=350 if restart else 220,
                boot=True, name="actor-trial", robust={"sha256": "v10"})
    write, rows, targets = np.zeros((n, 19)), np.zeros((n+1, 59)), np.zeros((n, 50))
    feedback = np.zeros((n, 52))
    write[:, 0] = 1
    write[244:, 1] = targets[244:, 1] = 1
    rows[:, 0], targets[:, 0] = np.arange(n+1), np.arange(n)
    phases = np.full(n, "walk", dtype="U16")
    phases[244:] = "transfer"
    phases[k-13:k+1] = "place_RL" if leg == 2 else "place_RR"
    rows[k:k+3, 10+leg] = [12., 9. if active else 5., 11.]
    rows[k:k+3, 10+(leg ^ 1)] = [5., 6., 4.]
    feedback[:, 12:16] = rows[:-1, 10:14]
    z = dict(write=write, rows=rows, trace=np.zeros((n, 39)), robust_targets=targets,
             robust_feedback=feedback, robust_policy_raw=np.zeros((n, 12)), rl_sensors=np.zeros((n, 26)),
             robust_phase=phases, arm_target=np.zeros((n, 4)), arm_measured=np.zeros((n, 12)),
             domain_contacts=np.empty((0, 3)), domain_force=np.empty((0, 4)), pos=np.array([]), quat=np.array([]),
             fault="", rl_checkpoint="v10", rl_updates=10, plan_hash="plan")
    if restart:
        case.update(gen2_restart="stand", switch=[[40, [0, 0, 0]], [260, [1, 0, 0]]])
        dispatch = z["gen2_dispatch"] = np.zeros((n, 6))
        dispatch[:, 0] = np.arange(n)
        dispatch[:, 1] = np.maximum(-1, np.arange(n)-40)
        dispatch[:245:2, 2] = 1
        feedback[260:, 0] = rows[260:, 56] = 1.
    if active:
        z["cts_late_bearing"] = np.array([[k, leg, 1, 13, 12, 12., 1., .8, 1., .005],
                                           [k+1, leg, 0, 13, 12, 9., .8, .6, .8, .004]])
        targets[k:k+2, 26+3*leg] = targets[k:k+2, 38+3*leg] = write[k:k+2, 7+3*leg] = .02
    z["case"] = json.dumps(case)
    return case, z


@pytest.mark.parametrize("restart,leg", [(False, 2), (True, 3)])
def test_stop_before_first_fresh_cts(restart, leg):
    case, a = sample(False, restart, leg)
    _, b = sample(True, restart, leg)
    detail = late.compare_traces(a, b, case, "off", SCENES)
    assert detail["writer"]["first"] == TRIGGER and detail["trace"] == 2
    event, = detail["events"]
    assert event["waiting_restart"] is restart and event["stop_tick"] == (40 if restart else 220)
    assert event["leg"] == ("RL" if leg == 2 else "RR")
    assert event["before"]["load_N"] == [12., 5., 11.]
    assert event["after"]["opposite_unsupported"] == [True, False, True]
    assert not event["before"]["confirmed_two_ticks"] and event["after"]["confirmed_two_ticks"]
    assert event["after"]["next_two_loaded"] and not event["before"]["next_two_loaded"]


def test_short_window_is_unknown():
    _, z = sample(True)
    result = late.load_window(z["rows"][:TRIGGER+2], TRIGGER, 2)
    assert result["confirmed_two_ticks"] and result["next_two_loaded"] is None


@pytest.mark.parametrize("error", ["age", "dispatch", "walking", "actual", "prior_release", "load", "step",
                                    "decay", "contacts", "sensor", "physics", "writer", "motor", "actor"])
def test_reject_invalid_restart_or_prefix(error):
    case, a = sample(False, True)
    _, b = sample(True, True)
    k = TRIGGER
    if error == "age":
        b["gen2_dispatch"][k, 1] = -1
    elif error == "dispatch":
        b["gen2_dispatch"][k, 2] = 1
    elif error == "walking":
        b["robust_phase"][k+1] = "walk"
    elif error == "actual":
        b["gen2_dispatch"][k, 3] = b["trace"][k, 0] = 1.
    elif error == "prior_release":
        for z in (a, b):
            z["gen2_dispatch"][261, 1] = -1
    elif error == "load":
        b["cts_late_bearing"][0, 5] = 8.
    elif error == "step":
        b["cts_late_bearing"][0, 3] = 12
    elif error == "decay":
        b["cts_late_bearing"][1, 8] = .7
    elif error == "contacts":
        b["domain_contacts"] = np.array([[k-1, 4, 30]])
    elif error == "sensor":
        b["rl_sensors"][k, -1] = 1.
    elif error == "physics":
        b["rows"][k, 5] = 1.
    elif error == "writer":
        b["write"][k, -1] = 1.
    elif error == "motor":
        b["write"][k-2, -1] = b["robust_targets"][k-2, -1] = b["robust_targets"][k-2, 37] = .1
    else:
        b["robust_targets"][k, 2] = .02
    with pytest.raises(ValueError):
        late.compare_traces(a, b, case, "parent", SCENES)


def test_no_shift_requires_replay_including_verdict(monkeypatch, tmp_path):
    _, a = sample(False)
    _, b = sample(False)
    b["cts_late_bearing"] = np.empty((0, 10))
    def score(key):
        return dict(evidence=dict(name="actor-trial", engine="native", hash=key, plan="plan"),
                    role="v10", scene="s0", key="WQ", ticks=len(a["write"]), stop={"release": 220},
                    checkpoint="v10", fault="", first_violation=None, **dict.fromkeys(late.pairs.FLAGS, True))
    old, new = score("a"), score("b")
    monkeypatch.setattr(late.pairs, "source", lambda field, r: nullcontext(a if r is old else b))
    row = late.compare(tmp_path, "parent", old, new, SCENES)
    assert row["events"] == [] and row["writer"]["first"] is None
    new["stand"] = False
    with pytest.raises(ValueError, match="without output"):
        late.compare(tmp_path, "parent", old, new, SCENES)
    new["stand"] = True
    b["arm_measured"][-1, 0] += 1
    with pytest.raises(ValueError):
        late.compare(tmp_path, "parent", old, new, SCENES)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def manifest(base, name, seed, monkeypatch):
    kit = base / name
    queue = base / "v2-deadline968" / name
    trials = [name[3:] + suffix for suffix in ("b0", "b1")]
    pins = {key: save(kit / key, key) for key in ("files.sha256", "stage.sha256", "acquisition.ok")}
    cfg = dict(core=name, roles="controls", seed=seed, board=1, study=late.STUDY, role="role",
               source=pins["stage.sha256"], groups=dict(zip(trials, ("m2impact-weak", "m2impact-new"))))
    bound = {p: dict(count=32, role="role", code="code", plan=t) for t, p in cfg["groups"].items()}
    proof = dict(study=late.STUDY, input_only=True, promote=False, seeds={str(seed): bound},
                 refs={k[10:]: v for k, v in late.pairs.REFERENCE_PINS.items()})
    monkeypatch.setattr(late, "FROZEN", save(base / "v2-frozen1186/inputs.json", proof))
    pins["registration.json"] = save(kit / "registration.json", cfg)
    rows = {}
    for role, prefix in late.pairs.ROLES.items():
        rows[role] = {}
        for i, scene in enumerate(sorted(SCENES)):
            ev = dict(job=trials[i%2], name=prefix+"-"+scene, hash=role+scene, gpu=late.pairs.GPU,
                      code="code", plan=trials[i%2])
            rows[role][scene] = dict(scene=scene, updates=10, evidence=ev, fault="",
                                     **dict.fromkeys(late.pairs.FLAGS, True))
    pins["scores.json"] = save(kit / "scores.json", dict(records=rows, seed=seed, study=late.STUDY,
                                                          public=True, promote=False, sealed=False))
    review = save(kit / "review.ok", "".join(f"{v}  {kit/k}\n" for k, v in pins.items()))
    request = save(queue / "job.json", dict(kit=name, gpu=1, uuid=late.pairs.GPU, trials=trials, pin=pins["files.sha256"]))
    save(queue / "intent.json", dict(request=request))
    save(queue / "result.json", dict(state="verified", review=review, request=request, code=0))


@pytest.mark.parametrize("name,seed", late.JOBS.items())
def test_combined_public_inventory_and_pins(tmp_path, monkeypatch, name, seed):
    manifest(tmp_path, name, seed, monkeypatch)
    def reference(base, original, plant, group):
        assert plant == seed
        cases = sorted(SCENES)[:16] if group == "m2" else sorted(SCENES)[16:]
        return original, {role: dict.fromkeys(cases, group) for role in late.pairs.ROLES}
    def compare(field, role, old, new, scenes):
        assert scenes == SCENES
        return dict(trace=1, writer={"first": 10}, fault=["", ""],
                    **dict.fromkeys(late.pairs.FLAGS, [old == "m2", role == "parent"]))
    monkeypatch.setattr(late.pairs, "verified", reference)
    monkeypatch.setattr(late, "compare", compare)
    result = late.review(tmp_path, name)
    assert len(result["reference_reviews"]) == 2 and result["promote"] is False
    assert result["summary"]["total"]["pairs"] == 64
    assert result["summary"]["parent"]["recovered"]["passed"] == 16
    assert result["summary"]["off"]["lost"]["balance"] == 16
    save(tmp_path / name / "stage.sha256", "changed")
    with pytest.raises(ValueError, match="changed input"):
        late.review(tmp_path, name)


def test_reject_swapped_frozen_identity(tmp_path, monkeypatch):
    name, seed = next(iter(late.JOBS.items()))
    manifest(tmp_path, name, seed, monkeypatch)
    path = tmp_path / "v2-frozen1186/inputs.json"
    proof = late.pairs.read(path)
    proof["seeds"][str(seed)]["m2impact-weak"]["code"] = "other"
    monkeypatch.setattr(late, "FROZEN", save(path, proof))
    with pytest.raises(ValueError):
        late.verified(tmp_path, name, seed)


def test_missing_result(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["pairs", "--base", str(tmp_path), "--out", str(tmp_path / "out"), "v2-control118610"])
    assert late.main() == 2 and json.loads(capsys.readouterr().out)["state"] == "pending"
    assert not (tmp_path / "out").exists()
