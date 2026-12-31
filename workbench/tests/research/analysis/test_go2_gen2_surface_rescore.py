"""A role265 scorer exception permits read-only replay of that panel only."""
import json
from types import SimpleNamespace

import pytest

from workbench.research.analysis import go2_gen2_surface_rescore as replay
from workbench.research.analysis.go2_gen2_surface_role_audit import _receipt


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return replay.fingerprint(path)


def seal(path, names):
    return write(path, "".join(f"{replay.fingerprint(path.parent/name)}  {name}\n"
                               for name in sorted(names)))


@pytest.fixture
def batch(tmp_path, monkeypatch):
    root = tmp_path/"root"
    kit = root/"v2-role265"
    tag, index = "level259s", 3
    trial = f"v9probe264{tag}{index}"
    job = root/("jobs-"+trial)
    analysis = tmp_path/"scorer/analysis"
    monkeypatch.setattr(replay, "ANALYSIS", analysis)
    parents = {k: root/f"jobs-upper112-edge-{k}/optimized/work/trials/results/{k}-v9.npz"
               for k in replay.V9}
    weights = {key: write(path, key) for key, path in parents.items()}
    monkeypatch.setattr(replay, "V9", weights)
    gpu = next(uuid for uuid, i in replay.GPUS.items() if i == 1)
    device = dict(weights=weights, gpu_uuid=gpu, screen_bundle="screen")
    old = root/"v2-support260"
    write(old/"run.rc", "0")
    write(old/"selected-gpu", "1")
    write(old/"chosen-field", "smooth248")
    write(old/"review.ok", "D2")
    write(kit/"run.rc", "1")
    write(kit/"selected-gpu", "1")
    modules = ("hind_support", "support_choice", "surface_settle_pair", "surface_role_audit")
    sources = ["replay.py", *(f"go2_gen2_{name}.py" for name in modules)]
    for name in sources:
        write(kit/name, name)
        write(analysis/("go2_gen2_stand_trim.py" if name == "replay.py" else name), name)
    seal(kit/"files.sha256", sources)
    for name in ("sources.sha256", "basis.json", "../v2-support260/preflight.ok",
                 "../v2-panel261/review.ok", "stage.sha256"):
        write(kit/name, name)
    plans = [f"{name}{i}.json" for i in range(4) for name in ("d2", "public")]
    for name in plans:
        write(kit/name, name)
    for t in replay.TAGS:
        write(kit/(t+".json"), device)
        references = [f"../v9probe264{t}0/plans/{name}.json" for name in ("d2", "public")]
        for name in references:
            write(kit/name, name.split("/")[-1].replace(".json", "0.json"))
        seal(kit/(t+".ok"), [t+".json", *references])
    preflight = seal(kit/"preflight.ok", [
        "files.sha256", "sources.sha256", "basis.json", "../v2-support260/preflight.ok",
        "../v2-panel261/review.ok", *plans, *(t+s for t in replay.TAGS for s in (".json", ".ok"))])
    monkeypatch.setattr(replay, "PREFLIGHT", preflight)
    support = {"studies": {tag: {"gpu": gpu}}}
    choice = {"candidate": tag}
    monkeypatch.setattr(replay, "compare", lambda root, through, mode: support)
    monkeypatch.setattr(replay, "choose", lambda evidence, field: choice)
    write(kit/"support.json", support)
    write(kit/"choice.json", choice)
    seal(kit/"selection.ok", ["selected-gpu", "support.json", "choice.json",
                             "stage.sha256", "../v2-support260/review.ok", tag+".ok"])
    log = kit/f"review{index}.log"
    servo = kit/tag/"workbench/research/analysis/go2_gen2_surface_servo.py"
    write(log, f"""Traceback (most recent call last):
  File "{kit}/review.py", line 43, in <module>
  File "{servo}", line 51, in verify_servo
    motor = _matrix(z, "terminal_trace", (n-count, 39))
  File "{servo}", line 16, in _matrix
ValueError: invalid terminal_trace timeline
""")
    write(root/"jobs-v9probe264level259s1/transport.json", "successful sibling")
    write(root/trial/"plans/public.json", f"public{index}.json")
    plan = write(root/trial/"plans/d2.json", f"d2{index}.json")
    roles, files, research = {}, {}, {}
    optimized = job/"optimized"
    for name in ("go2_compound_finish", "go2_repair_finish", "go2_gen2_pitch_support",
                 "go2_gen2_floor_gap", "go2_gen2_stance_load", "go2_gen2_surface_roles",
                 "go2_gen2_landing_preload"):
        research[name+".py"] = dict(sha256=write(analysis.parent/"experiments"/(name+".py"), name))
    for role in ("base", "off226101", "off226102", *weights):
        roles[role] = {}
        for key in replay.KEYS:
            name = f"surface3-carry-{index}-{key}"
            filename = role+"-"+name+".npz"
            pin = files[filename] = write(optimized/"work/trials/results"/filename, filename)
            ticks = dict(residual_position_ticks=0, residual_torque_ticks=0, position_ticks=117)
            roles[role][name] = dict(sha256=pin, transport=dict(servo=ticks), fault="")
    affected = roles["dr226101"]["surface3-carry-3-AQ"]
    affected.update(fault="unloaded_stand", execution="aborted", status="FAIL", passed=False)
    report = dict(trial=trial, panel=index, version=9, bundle="screen", plan=plan, weights=weights,
                  public_only=True, analysis_only=True, training=False, promote=False,
                  records={"friction_load_arm": roles})
    artifacts = {"work/trials/results/"+k: dict(sha256=v) for k, v in files.items()}
    meta = dict(accepted=True, complete=True, inputs=dict(research=research), artifacts=artifacts)
    proof = dict(job="optimized", manifest=write(optimized/"manifest.json", meta),
                 result=write(optimized/"work/trials/receipt.json", dict(accepted=True, files=files)))
    write(job/"state.json", dict(verified=proof, job="optimized", gpu=gpu, analysis_only=True,
                                 experiment="v9probe264", started=1., finished=2.,
                                 training=False, promote=False))

    def audit(top, name, i, actual, actors, *, version, pitch_feedback):
        assert (top, name, i, actual) == (root, trial, index, device)
        assert actors == {k: str(v) for k, v in parents.items()}
        assert version == 9 and pitch_feedback is True
        _receipt(optimized, [{"name": k[:-4]} for k in files], meta)
        return report

    monkeypatch.setattr(replay, "audit", audit)
    return SimpleNamespace(root=root, kit=kit, job=job, log=log, tag=tag, trial=trial,
                           report=report, affected=affected, roles=roles, index=index)


def test_returns_only_recomputed_transport_without_writes(batch, capsys):
    def snapshot():
        return {p: (p.stat().st_mtime_ns, replay.fingerprint(p))
                for p in batch.root.rglob("*") if p.is_file()}

    before = snapshot()
    assert replay.main([str(batch.root), "3"]) == 0
    assert json.loads(capsys.readouterr().out) == batch.report
    assert snapshot() == before


@pytest.mark.parametrize("index", (True, "3", 3.0, -1, 4))
def test_exact_panel_number_only(index):
    with pytest.raises(ValueError, match="panel index"):
        replay.rescore(".", index)


@pytest.mark.parametrize("text", ("", "ValueError: invalid terminal_trace timeline\n",
                                  "traceback", "tag", "line", "another", "unrelated"))
def test_requires_original_failure(batch, text):
    original = batch.log.read_text()
    text = {"traceback": original+original, "tag": original.replace(batch.tag, "reach259s"),
            "line": original.replace("line 51", "line 52"), "another": original+"Error\n",
            "unrelated": original.replace("terminal_trace", "pressure_pair")}.get(text, text)
    write(batch.log, text)
    with pytest.raises(ValueError):
        replay.rescore(batch.root, 3)


@pytest.mark.parametrize("relative", (
    "v2-role265/run.rc", "v2-role265/preflight.ok", "v2-role265/selection.ok",
    "v2-role265/sources.sha256", "v2-role265/choice.json", "v2-role265/review.ok",
    "v2-role265/probe3.ok", "v2-role265/d23.json", "v2-support260/selected-gpu",
    "v9probe264level259s3/plans/d2.json", "v9probe264level259s3/plans/public.json",
    "jobs-v9probe264level259s3/optimized/manifest.json",
    "jobs-v9probe264level259s3/optimized/work/trials/receipt.json",
    "jobs-v9probe264level259s3/optimized/work/trials/results/dr226101-surface3-carry-3-AQ.npz",
    "jobs-upper112-edge-dr226101/optimized/work/trials/results/dr226101-v9.npz",
    "jobs-v9probe264level259s3/transport.json"))
def test_never_overwrites_or_repairs_missing_evidence(batch, relative, capsys):
    path = batch.root/relative
    write(path, "changed")
    assert replay.main([str(batch.root), "3"]) == 2
    assert not capsys.readouterr().out
    assert path.read_text() == "changed"


@pytest.mark.parametrize("problem", ("sibling", "no_fault", "false_pass", "active_off",
                                     "missing", "swapped", "promote", "device", "preload"))
def test_rejects_unrelated_or_inconsistent_reports(batch, problem):
    if problem == "sibling":
        with pytest.raises(ValueError):
            replay.rescore(batch.root, 1)
        return
    if problem == "no_fault":
        batch.affected["fault"] = ""
    elif problem == "false_pass":
        batch.affected["passed"] = True
    elif problem == "active_off":
        row = batch.roles["off226101"]["surface3-carry-3-AQ"]
        row["transport"]["servo"]["residual_position_ticks"] = 1
    elif problem == "missing":
        del batch.roles["nom226102"]
    elif problem == "swapped":
        batch.affected["sha256"] = batch.roles["base"]["surface3-carry-3-AQ"]["sha256"]
    elif problem == "promote":
        batch.report["promote"] = True
    elif problem == "device":
        state = batch.job/"state.json"
        write(state, dict(replay.read(state), gpu="other"))
    else:
        write(replay.ANALYSIS.parent/"experiments/go2_gen2_landing_preload.py", "wrong")
    with pytest.raises(ValueError):
        replay.rescore(batch.root, 3)
