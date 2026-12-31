"""Synthetic files and actor rows only. No acquired evidence or simulation."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_credit as credit
from workbench.research.analysis import go2_gen2_surface_keep_audit as audit
from workbench.research.experiments import go2_gen2_actor as actor
from workbench.tools.bench.evidence import artifacts, check_artifacts


def _save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return audit.fingerprint(path)


@pytest.fixture(params=[("toe259f", "first248arm", 1, "v2-cert271"),
                        ("toe413", "joint413arm", 2, "v2-cert426"),
                        ("toe370", "buffer370arm", 2, "v2-cert385")])
def sample(tmp_path, monkeypatch, request):
    controller, screen, board, certificate = request.param
    # Only the physical engines and scorers are stubbed. Run the actual role
    # expansion, manifest cross-checks, case joins and compare() file reader.
    roles, public = audit.roles, audit.public
    root, source, trial = tmp_path/"run", tmp_path/"source", "keep3-000"
    paths, parents, weights = {}, {}, {}
    for i, tag in enumerate(public.V9):
        w = np.full(actor.SHAPE, .01*(1+i))
        paths[tag] = tmp_path/f"{tag}-v15.npz"
        weights[tag] = actor.save(paths[tag], w, w*0., updates=15)
        if tag.startswith("dr"):
            path = paths["prev"+tag[2:]] = tmp_path/f"{tag}-v9.npz"
            parents[tag] = actor.save(path, -w, w*0., updates=9)
    monkeypatch.setattr(public, "V9", dict(public.V9, **parents))
    monkeypatch.setattr(public, "V15_RECEIPT", root/public.V15_RECEIPT.name)
    monkeypatch.setattr(roles, "KEEP_RECEIPT", root/roles.KEEP_RECEIPT.name)
    cert = dict(version=15, parents=parents, weights=weights)
    _save(source/certificate/public.V15_RECEIPT.name, cert)
    actor_pin = _save(public.V15_RECEIPT, cert)
    pins = {key: audit.fingerprint(path) for key, path in paths.items()}
    base = dict(name="same-0", key="WQ", n=420, tail=220, path="D2", gen2_terminal="angular135",
                gen2_ideal=True, gen2_walk_support="gravity", arm_diagnostics=True)
    cases = [base, dict(base, name="same-1", n=421, stratum="switch", split="A",
                        switch=[[160, [.8, 0., 0.]]])]
    folder = root/trial/"plans"
    public_pin = _save(folder/"public.json", cases)
    panel = public._digest([public._digest(c) for c in cases])
    registry = dict(stage=3, criteria_version=2, version=15, controller=controller, weights=pins,
                    plans={trial: public_pin}, panels={trial: panel}, promote=False, final_accepted=False,
                    scenes={trial: [audit.scene_id(c) for c in cases]})
    registration = _save(root/"registration.json", registry)
    receipt = _save(roles.KEEP_RECEIPT, audit._worker_record(registry, registration))
    plan = roles.expand(cases, paths, trial=trial)
    pin = _save(folder/"d2.json", plan)
    job = root/("jobs-"+trial)/"optimized"
    data = job/"work/trials"
    (data/"results").mkdir(parents=True)
    stand = tmp_path/"stand.npz"
    np.savez(stand, feet=np.zeros((4, 3)))
    monkeypatch.setattr(audit, "STAND_FILE", stand)
    monkeypatch.setattr(credit, "STAND_FILE", stand)
    monkeypatch.setattr(audit, "STAND", audit.fingerprint(stand))
    files = {}
    for c in plan:
        name = c["name"]+".npz"
        k = c["n"]+c["tail"]
        a = np.zeros((k+1, 59))
        a[-80:, 9] = 1.
        z = dict(rows=a, write=np.zeros((k, 19)), case=json.dumps(dict(c, boot=True)),
                 timing=np.zeros((k, 4)), solver_meta="{}", plan_hash=pin)
        if "robust" in c:
            z.update(robust_targets=np.zeros((k, 50)), rl_checkpoint=c["robust"]["sha256"])
        path = data/"results"/name
        np.savez_compressed(path, **z)
        files[name] = audit.fingerprint(path)
    _save(data/"receipt.json", dict(accepted=True, files=files))
    _save(data/"engine.json", dict(engine=audit.NATIVE))
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    research = {roles.KEEP_RECEIPT.name: dict(sha256=receipt),
                public.V15_RECEIPT.name: dict(sha256=actor_pin)}
    inputs = dict(research=research, sim_source={pose: dict(sha256=audit.STAND)},
                  model={}, engine={}, sim_yaml={})
    inputs.update({tag: {".": dict(sha256=v)} for tag, v in pins.items()})
    gpu = next(g for g, i in audit.GPUS.items() if i == board)
    device = dict(screen=screen, gpu_uuid=gpu, screen_bundle=audit.digest([inputs, gpu, "sim"]),
                  weights=pins, controller=controller, registration_sha256=registration,
                  receipt_sha256=receipt)
    executor = dict(gpu_uuid=gpu, roles=dict(sim=dict(image_id="sim")))
    _save(job/"manifest.json", dict(accepted=True, complete=True, executor=executor,
          artifacts=artifacts(job), inputs=dict(inputs, cases={".": dict(sha256=pin)})))

    def verify(job):
        meta = audit.read(job/"manifest.json")
        check_artifacts(job, meta)
        return meta

    def score(path, c, ref, role, *, v2):
        assert v2 and path.is_file() and role in ("candidate", "off", "D2")
        return dict(status="PASS", release=c["n"], ticks=c["n"]+220, criteria_version=2,
                    independent=True, solver_free=True, profile="flat", execution="finished",
                    command_hash="c", environment_hash="e", initial_hash="i", tracking_error=.2,
                    stable_tick=141, brake_peak_mm=1., brake_net_deg=.01, brake_slip_mm=1.)

    def servo(z, c):
        return dict(torque_ticks=c["n"], position_ticks=220, max_error_Nm=0.,
                    residual_torque_ticks=0, residual_position_ticks=0)

    def static(z, case, role, ref, paths, calibration):
        assert calibration == "empty" and "gen2_keep_roles" not in case
        return dict(bounded=True, role=role)

    monkeypatch.setattr(audit, "verify", verify)
    monkeypatch.setattr(audit, "baseline", lambda root: (None, "empty"))
    monkeypatch.setattr(audit, "verify_servo", servo)
    monkeypatch.setattr(audit, "static_measure", static)
    monkeypatch.setattr(credit, "rescore", score)
    monkeypatch.setattr(credit, "_motion", lambda *args: None)
    monkeypatch.setattr(credit, "realized", lambda *args, **kw: {})
    monkeypatch.setattr(credit, "contrast", lambda a, b, role: dict(next_tick=False, load_changed=False))
    return source, root, trial, cases, device, paths


def test_short_batch_joins_mixed_strata_on_names_with_all_roles(sample):
    report = audit.audit(*sample)
    assert set(report["scores"]) == {"same-0", "same-1"} and set(report["summary"]) == {"same", "switch"}
    assert report["analysis_only"] and not report["promote"] and not report["final_accepted"]
    assert len(report["artifacts"]) == 3+18
    for name, group in report["scores"].items():
        assert set(group) == audit.LABELS
        for role, row in group.items():
            assert row["transport"]["role"] == role
            assert row["sha256"] == report["artifacts"][f"work/trials/results/{role}-{name}.npz"]
            assert report["stand"][name][role] == (False,)*140 + (True,)*80
    assert audit.digest(report) == audit.digest(audit.audit(*sample))


@pytest.mark.parametrize("key", ["controller", "screen", "weights", "bundle", "plan", "roles",
                                  "manifest", "raw", "receipt", "source", "order"])
def test_invalid_binding_cannot_enter_replay(sample, key):
    source, root, trial, cases, device, paths = sample
    job = root/("jobs-"+trial)/"optimized"
    if key in ("screen", "controller"):
        device[key] = "other"
    elif key == "weights":
        paths["prev226101"] = paths["dr226101"]
    elif key == "bundle":
        device["screen_bundle"] = "a"*64
    elif key in ("plan", "roles"):
        plan = root/trial/"plans/d2.json"
        rows = audit.read(plan)
        _save(plan, rows[::-1] if key == "plan" else rows[:-1])
    elif key == "manifest":
        p = job/"manifest.json"
        _save(p, dict(audit.read(p), accepted=False))
    elif key == "raw":
        next((job/"work/trials/results").iterdir()).write_bytes(b"wrong")
    elif key == "source":
        _save(source/audit.replay_for(device["controller"]).study.certificate/audit.public.V15_RECEIPT.name, {})
    elif key == "receipt":
        _save(audit.roles.KEEP_RECEIPT, {})
    else:
        cases.reverse()
    with pytest.raises(ValueError):
        audit.audit(*sample)


def test_mutation_during_compare_is_detected(sample, monkeypatch):
    def altered(*args, **kwargs):
        result = credit.compare(*args, **kwargs)
        target = sample[1]/("jobs-"+sample[2])/"optimized/work/trials/receipt.json"
        target.write_bytes(target.read_bytes()+b" ")
        return result
    monkeypatch.setattr(audit, "compare", altered)
    with pytest.raises(ValueError, match="fingerprint"):
        audit.audit(*sample)


def test_loaded_assembly_receives_only_the_original_cases(sample, monkeypatch):
    _, root, trial, original, device, paths = sample
    cases = [dict(original[0], stratum="load", tail=300,
                  gen2_carry=dict(expected=dict(mode="H", payload=dict(mass_kg=.5))))]
    folder = root/trial/"plans"
    registry = audit.read(root/"registration.json")
    registry["plans"][trial] = _save(folder/"public.json", cases)
    registry["panels"][trial] = audit.public._digest([audit.public._digest(cases[0])])
    registry["scenes"][trial] = [audit.scene_id(cases[0])]
    pin = device["registration_sha256"] = _save(root/"registration.json", registry)
    device["receipt_sha256"] = _save(audit.roles.KEEP_RECEIPT, audit._worker_record(registry, pin))
    plan = audit.roles.expand(cases, paths, trial=trial)
    _save(folder/"d2.json", plan)
    seen = []
    monkeypatch.setattr(audit, "common_plant", seen.append)
    assert audit._plans(root, trial, cases, device, paths)[0] == plan
    assert len(plan) == 9 and seen == [cases]


@pytest.mark.parametrize("group", ["load", "load_arm", "arm_switch"])
def test_loaded_and_dynamic_use_original_transport_not_expanded_carry(group, monkeypatch):
    c = dict(name="previous", n=350, dynamic=group != "load", stratum=group)
    if group != "arm_switch":
        c["gen2_carry"] = {}
    role = "off226101"
    expected = dict(c, name=role+"-previous", gen2_screen=role, gen2_keep_roles={})
    z = dict(case=json.dumps(dict(expected, boot=True)), solver_meta="{}", timing=np.zeros((4, 4)),
             write=np.zeros((4, 19)), robust_targets=np.zeros((4, 50)))
    def measure(z, case, label, ref, paths, calibration):
        assert case is c and role == label and calibration == "reference"
        return dict(bounded=False)
    servo = dict(torque_ticks=4, position_ticks=0, max_error_Nm=0.,
                 residual_torque_ticks=0, residual_position_ticks=0)
    monkeypatch.setattr(audit, "transport_measure", measure)
    monkeypatch.setattr(audit, "verify_servo", lambda z, case: servo)
    args = z, expected, c, role, {}, {}, "reference"
    assert audit._observe(*args) == dict(bounded=False, servo=servo)
    servo["residual_torque_ticks"] = 1
    with pytest.raises(ValueError, match="active correction"):
        audit._observe(*args)
    z["timing"][0, 1] = .1
    with pytest.raises(ValueError, match="solver"):
        audit._observe(*args)
