"""Local 1206 admission, simulated Compose identity and receipt checks."""
from copy import deepcopy
import importlib.util
import json
from types import SimpleNamespace

import pytest

from workbench.research.support import go2_gen2_deadline_rehost as host


def service(image, labels):
    return dict(service=host.SERVICE, image_id=image, image_labels=labels.copy(),
                pythonpath=host.PYTHONPATH)


@pytest.fixture
def reference():
    return dict(host.OWNER, roles=dict(sim=service(host.PRIOR, host.OLD_LABELS)),
                configured_sim_image=host.IMAGE, cohort_reference_sha256=host.COHORT)


@pytest.fixture
def trial(tmp_path, monkeypatch):
    work = tmp_path/"control120610b0"
    monkeypatch.setattr(host, "ROOT", work)
    monkeypatch.setattr(host.dispatch, "PATHS", {"model": "model"})
    (work/"plans").mkdir(parents=True)
    rows = [dict(split="screen", name="actor-a")]
    cases = work/"plans/d2.json"
    cases.write_text(json.dumps(rows))
    weights = dict(dr226101_v10=str(work/"weights"))
    material = {}
    for key, name in (("model", "model"), ("dr226101_v10", "weights")):
        path = work/name
        path.write_text(key)
        material[key] = host.inventory(path)
    auth = dict(trial=work.name, gpu_uuid=host.GPU, image=host.IMAGE, parents=weights,
                screen="supportempty03", cases=host.fingerprint(cases),
                screen_bundle=host.digest([material, host.GPU, host.IMAGE]))
    return work, weights, rows, auth


def test_child_can_import_by_filename():
    spec = importlib.util.spec_from_file_location("standalone", host.__file__)
    child = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(child)
    assert child.ROOT == host.dispatch.ROOT and child.IMAGE != child.dispatch.IMAGE


def test_only_twelve_names_and_public_inputs(trial):
    work, weights, rows, auth = trial
    for seed in "12":
        for branch in "012":
            for panel in "01":
                name = f"control1206{seed}{branch}b{panel}"
                assert host.TRIAL.fullmatch(name)
    for name in ("control120510b0", "control120630b0", "control120613b0",
                 "control120610b2", "control120610b0extra"):
        with pytest.raises(ValueError, match="unauthorized"):
            host.batch_plan(work.with_name(name), weights, rows, dict(auth, trial=name))
    for change in (dict(image=host.PRIOR), dict(gpu_uuid="other"), dict(trial="control120621b0"),
                   dict(screen="other"), dict(cases="wrong"), dict(screen_bundle="wrong")):
        with pytest.raises(ValueError):
            host.batch_plan(work, weights, rows, dict(auth, **change))
    with pytest.raises(ValueError, match="unauthorized"):
        host.batch_plan(work, weights, [dict(split="private")], auth)
    (work/"weights").write_text("other")
    with pytest.raises(ValueError, match="physical configuration"):
        host.batch_plan(*trial)


@pytest.mark.parametrize("key", [*host.OWNER, "cohort_reference_sha256", "configured_sim_image",
                                 "image_id", "image_labels", "service", "pythonpath"])
def test_changed_old_binding_rejected(tmp_path, reference, key):
    target = reference if key in reference else reference["roles"]["sim"]
    target[key] = "other"
    with pytest.raises(ValueError):
        host.ScreenedSim(tmp_path, reference)


@pytest.fixture
def configured(monkeypatch):
    sim = service(host.IMAGE, host.LABELS)
    proof = dict(host.OWNER, roles={"sim": sim})

    def preflight(executor, plan, run):
        executor.owner = {"install_uuid": host.OWNER["install_uuid"]}
        executor.services = proof["roles"]
        return proof

    def inspect(executor, *cmd):
        assert cmd == ("image", "inspect", host.IMAGE)
        return json.dumps([dict(Id=host.IMAGE, Config=dict(Labels=host.LABELS))])

    monkeypatch.setattr(host.ComposeExecutor, "preflight", preflight)
    monkeypatch.setattr(host.ComposeExecutor, "_docker", inspect)
    return proof


@pytest.mark.parametrize("key", ["service", "image_id", "image_labels", "engine_id", "gpu_uuid"])
def test_current_service_must_match(tmp_path, trial, reference, configured, key):
    target = configured if key in configured else configured["roles"]["sim"]
    target[key] = "wrong"
    with pytest.raises(ValueError, match="changed demo"):
        host.ScreenedSim(tmp_path, reference).preflight(host.batch_plan(*trial), tmp_path)


def test_acquisition_keeps_prior_and_checks_both_engine_files(
        tmp_path, monkeypatch, trial, reference, configured):
    work, _, _, auth = trial
    original = deepcopy(reference)
    prior = tmp_path/"jobs-supportempty03/optimized/work/trials/engine.json"
    prior.parent.mkdir(parents=True)
    prior.write_text('{"engine": 1}')
    monkeypatch.setattr(host, "ENGINE", host.fingerprint(prior))
    path = tmp_path/("jobs-"+work.name)/"optimized"
    folder = path/"work/trials"

    def run(plan, target, executor):
        assert target == path and plan.stages[0].gpu and plan.stages[0].role == "sim"
        proof = executor.preflight(plan, target)
        assert proof["reference_sim_image"] == host.PRIOR
        assert proof["configured_sim_image"] == proof["rehost"]["image"] == host.IMAGE
        folder.mkdir(parents=True)
        (folder/"engine.json").write_bytes(prior.read_bytes())
        (folder/"engine-audit.json").write_text(json.dumps(dict(engine_sha256=host.ENGINE)))
        (folder/"receipt.json").write_text("{}")
        (target/"manifest.json").write_text(json.dumps(dict(complete=True, accepted=True, executor=proof)))

    monkeypatch.setattr(host, "run", run)
    monkeypatch.setattr(host, "verify", lambda target: host.read(target/"manifest.json"))
    monkeypatch.setattr(host.shutil, "disk_usage", lambda _: SimpleNamespace(free=10*2**30))
    monkeypatch.setattr(host.subprocess, "check_output", lambda *a, **kw: host.GPU)
    monkeypatch.setattr(host.os.path, "samefile", lambda fd, p: fd == 8 and p == tmp_path/"go2-gen2-gpu1.lock")
    locks = []
    monkeypatch.setattr(host.fcntl, "flock", lambda fd, flags: locks.append((fd, flags)))
    args = work, reference, host.batch_plan(*trial), auth, 8, dict(
        experiment=work.name, training=False, promote=False)
    host.acquire(*args)
    assert locks == [(8, host.fcntl.LOCK_EX | host.fcntl.LOCK_NB)]
    assert reference == original
    verified = host.read(path.parent/"state.json")["verified"]
    assert verified["engine_audit"] == host.fingerprint(folder/"engine-audit.json")
    with pytest.raises(FileExistsError):
        host.acquire(*args)
    (folder/"engine-audit.json").unlink()
    with pytest.raises(ValueError, match="audit"):
        host.check_engine(tmp_path, path)
    (folder/"engine.json").write_text('{"engine":1}')
    with pytest.raises(ValueError, match="engine bytes"):
        host.check_engine(tmp_path, path)
