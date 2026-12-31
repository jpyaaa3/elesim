"""Offline stage-two authorization, controller replay and provenance checks."""
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_stage_two_transport as transport
from workbench.research.support.go2_gen2_stage_two import expand
from workbench.research.support.go2_gen2_stage_two_development import COMMANDS, scene_id


def test_live_tracking_integrates_only_admitted_turn_samples():
    case = dict(n=273, scales=[1.2, 1., .9], gen2_restart="stand")
    n = case["n"] + 2
    rows, trace = np.zeros((n+1, 59)), np.zeros((n, 39))
    dispatch = np.zeros((n, 6))
    dispatch[:, 0] = np.arange(n)
    dispatch[:, 1] = -1
    dispatch[48:268, 1] = np.arange(220)
    dispatch[273:, 1] = np.arange(2)
    # Body yaw is 90 degrees. Actual longitudinal velocity is .5 m/s.
    rows[:, 6] = 90.
    rows[:, 15] = .5
    rows[:, 19] = .6
    rows[:48, 56:] = [.8, 0., .8]
    rows[268:270, 56:] = [.8, 0., .8]
    rows[270, 56:] = [0., .35, .8]
    rows[271:273, 56:] = [.8, 0., .8]
    trace[:, :3] = rows[:-1, 56:]
    shift = np.array([.003, 0., .002])
    trace[47, :3] += shift
    trace[268, :3] += (1 + .995)*shift
    trace[269, :3] += (1 + .995 + .995**2)*shift
    trace[:, :3] *= case["scales"]
    dispatch[:, 3:] = trace[:, :3]
    z = dict(rows=rows, trace=trace, write=np.zeros((n, 19)), gen2_dispatch=dispatch)
    result = transport.tracking(z, case)
    assert result["ticks"] == 53 and result["adjusted"] == 3
    assert result["maximum_error"] < 1.e-12
    # Internal braking targets still need to agree with the dispatch log.
    dispatch[49, 3] = .1
    with pytest.raises(AssertionError):
        transport.tracking(z, case)
    dispatch[49, 3] = 0.
    trace[47, 0] = dispatch[47, 3] = .96
    with pytest.raises(ValueError, match="cruise command"):
        transport.tracking(z, case)


def test_partial_tracking_has_no_fabricated_tail():
    z = dict(rows=np.zeros((19, 59)), trace=np.zeros((18, 39)), write=np.zeros((18, 19)))
    assert transport.tracking(z, dict(n=425))["ticks"] == 18
    with pytest.raises(ValueError, match="restart"):
        transport.tracking(z, dict(n=425, gen2_restart="stand"))
    z["trace"] = z["trace"][:-1]
    with pytest.raises(ValueError, match="history"):
        transport.tracking(z, dict(n=425))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return transport.fingerprint(path)


@pytest.fixture
def authorized(tmp_path, monkeypatch):
    trial = "dev2Aload0"
    plans = tmp_path / trial / "plans"
    job = tmp_path / ("jobs-"+trial) / "optimized"
    cases = []
    for i, key in enumerate(COMMANDS):
        c = dict(name="A-load-"+key, key=key, n=450+i, split="A", stratum="load")
        cases.append(dict(c, scene=scene_id(c)))
    public = save(plans / "public.json", cases)
    registration = save(tmp_path / "registration.json", dict(
        stage=2, criteria_version=2, attempt=0, splits={"A": {trial: public}}))
    paths, weights = {}, {}
    for tag in transport.LABELS:
        if tag == "base" or tag.startswith("off"):
            continue
        name = "dr"+tag[4:]+"-v3.npz" if tag.startswith("prev") else tag+"-v9.npz"
        f = tmp_path / name
        f.write_bytes(tag.encode())
        weights[tag], paths[tag] = transport.fingerprint(f), str(f)
    plan = save(plans / "d2.json", expand(cases, paths))
    approval = dict(weights=weights, gpu_uuid="gpu", registration_sha256=registration)
    source = tmp_path / "approval.json"
    pin = save(source, approval)
    prior = dict(approval, next_trial=trial, approval_sha256=pin, inputs={}, promote=False,
                 stop=False, bundle=None)
    review = tmp_path / "prior.json"
    previous = save(review, prior)
    save(job / "work/trials/engine.json", dict(native=transport.NATIVE))
    stand = tmp_path / "stand.npz"
    stand.write_bytes(b"stand")
    monkeypatch.setattr(transport, "STAND_FILE", stand)
    monkeypatch.setattr(transport, "STAND", transport.fingerprint(stand))
    inputs = {k: {".": {"sha256": value}} for k, value in dict(weights, cases=plan).items()}
    inputs.update(research={}, engine={}, model={}, sim_yaml={}, sim_source={
        "elesim_sim/robot/go2/home_gait/loaded_stand.npz": dict(sha256=transport.STAND)})
    meta = dict(accepted=True, complete=True, inputs=inputs,
                executor=dict(gpu_uuid="gpu", roles={"sim": dict(image_id="image")}))
    monkeypatch.setattr(transport, "verify", lambda path: meta)
    monkeypatch.setattr(transport, "_registration", lambda *args: {trial: cases})
    monkeypatch.setattr(transport, "_screen", lambda *args: None)
    monkeypatch.setattr(transport, "checkpoints", lambda root: paths)
    monkeypatch.setattr(transport, "_reference", lambda *args: {})
    groups = {tag: {c["name"]: {} for c in cases} for tag in transport.LABELS}

    def compare(root, name, actors, callback, *, previous):
        assert previous and actors == weights and name == trial
        return dict(trial=name, plan=plan, weights=actors, analysis_only=True,
                    summary={}, records=dict(load=groups))

    monkeypatch.setattr(transport, "compare", compare)
    return [tmp_path, trial, source, pin, review, previous], groups, meta


def test_frozen_72_roles_and_retry(authorized):
    args, groups, _ = authorized
    result = transport.audit(*args)
    path = args[0] / "jobs-dev2Aload0/transport.json"
    expected = transport.fingerprint(path)
    assert result["analysis_only"] and result["split"] == "A"
    assert not result["public_only"] and not result["promote"]
    assert sum(map(len, result["records"]["load"].values())) == 72
    for key in list(groups)[::-1]:
        groups[key] = groups.pop(key)
    transport.audit(*args)
    assert transport.fingerprint(path) == expected


@pytest.mark.parametrize("change", ["approval", "next", "stop", "gpu", "actor", "role", "plan"])
def test_no_report_on_missing_or_unapproved_inputs(authorized, change):
    args, groups, meta = authorized
    if change == "approval":
        args[3] = "1"*64
    elif change in ("next", "stop"):
        data = transport.read(args[4])
        data.update({"next_trial": "dev2Bload0"} if change == "next" else {"stop": True})
        args[5] = save(args[4], data)
    elif change == "gpu":
        meta["executor"]["gpu_uuid"] = "other"
    elif change == "actor":
        (args[0] / "dr226101-v9.npz").write_bytes(b"replacement")
    elif change == "role":
        groups.pop("prev226101")
    elif change == "plan":
        path = args[0] / args[1] / "plans/d2.json"
        save(path, transport.read(path)[::-1])
    with pytest.raises(ValueError):
        transport.audit(*args)
    assert not (args[0] / "jobs-dev2Aload0/transport.json").exists()


@pytest.mark.parametrize("tag, actor", [("base", None), ("off226101", "dr226101"),
                                         ("prev226102", "prev226102")])
def test_actor_and_transport_routing(monkeypatch, tag, actor):
    from workbench.research.analysis import go2_gen2_stand_trim

    replayed = []
    monkeypatch.setattr(transport, "replay", lambda z, path, ref: replayed.append(path))
    monkeypatch.setattr(transport, "analyze", lambda z, c, b: dict(bounded=True))
    monkeypatch.setattr(transport, "arm_evidence", lambda z, c, r: dict(bounded=False))
    monkeypatch.setattr(transport, "tracking", lambda z, c: dict(ticks=3))
    monkeypatch.setattr(go2_gen2_stand_trim, "check", lambda z, ref: {"hold_active": 3})
    monkeypatch.setattr(transport, "replay_trace", lambda z, ref: dict(ticks=2))
    inputs = (tag, {"feet": 1}, {actor: actor}, {"resistance": 1})
    x = transport._measure({"fault": ""}, {"gen2_carry": {}}, *inputs)
    y = transport._measure({"fault": "body_envelope"}, {}, *inputs)
    assert x["bounded"] and "damping" in x and x["trim"]["hold_active"] == 3
    assert not y["bounded"] and "damping" not in y
    assert replayed == ([Path(actor)]*2 if actor else [])
