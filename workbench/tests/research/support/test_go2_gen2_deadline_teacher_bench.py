"""Installed-acquisition checks with no GPU, engine, Docker or solver."""
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import zipfile

import pytest

from workbench.research.support import go2_gen2_deadline_rehost as host
from workbench.research.support import go2_gen2_deadline_teacher_bench as bench
from workbench.tools.bench import catalog, compose


def row(name):
    return dict(name=name, scene="public", split="screen", deadline_trial=dict(
        training_only=True, group="teacher", promote=False))


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path/"teacher12341ag0"
    (root/"plans").mkdir(parents=True)
    monkeypatch.setattr(host, "ROOT", root)
    research = root/host.dispatch.PATHS["research"]
    research.mkdir(parents=True)
    engine = research/"go2_gen2_engine.py"
    engine.write_text("pinned")
    monkeypatch.setattr(bench, "LOADER", bench.pin(engine))
    item = row("teacher-G-WQ-AE")
    data = dict(row=item, manifest=dict(sha256=bench.CLOCK), seed=226101, check=dict(
        name=item["name"]+"--A-226101", seed=226101, scene="public"))
    path = root/"plans/d2.json"
    path.write_text(json.dumps(data))
    return path, data


def test_scope_and_rehost_bytes(trial):
    cases, _ = trial
    assert bench.pin(Path(host.__file__)) == bench.REHOST
    assert bench.TRIAL.fullmatch("teacher12342ah3") and bench.TRIAL.fullmatch("teacher12351d2g")
    for name in ("control120610b0", "teacher12343ag0", "teacher12341ah4", "teacher12341d2g0"):
        assert not bench.TRIAL.fullmatch(name)
    source = bench.source_pin(host.ROOT)
    plan, _, names, _ = bench.plan_for(host, bench.pin(cases))
    assert names == ["teacher-G-WQ-AE--A-226101"]
    assert plan.stages[0].module.endswith(".go2_gen2_teacher_run")
    assert plan.stages[0].args[2:4] == ("--source", "{research}")
    assert plan.stages[0].gpu and plan.stages[0].role == "sim"
    assert not any(k.startswith("dr") for k in plan.inputs)
    previous = bench.pin(cases)
    cases.write_text("[]")
    assert bench.source_pin(host.ROOT) == source
    with pytest.raises(ValueError, match="registered plan"):
        bench.plan_for(host, previous)
    (host.ROOT/"extra").write_bytes(b"x")
    assert bench.source_pin(host.ROOT) != source


def test_teacher_mount_uses_one_readonly_tree_for_package_and_flat_imports(trial, monkeypatch):
    cases, _ = trial
    root = host.ROOT.with_name("teacher12351ag0")
    host.ROOT.rename(root)
    monkeypatch.setattr(host, "ROOT", root)
    monkeypatch.setattr(catalog, "ROOT", root)
    folder = root/bench.RESEARCH
    (folder/"go2_gen2_teacher_run.py").write_text("import go2_gen2_teacher_trial\n")
    (folder/"go2_gen2_teacher_trial.py").write_text("import go2_flat_ab\n")
    (folder/"go2_flat_ab.py").write_text("")
    worker = root/"workbench/research/support/worker.py"
    worker.parent.mkdir()
    worker.write_text("")
    builder = root/"workbench/tools/bench/compose.py"
    builder.parent.mkdir(parents=True)
    shutil.copyfile(compose.__file__, builder)
    plan, _, _, physical = bench.plan_for(host, bench.pin(root/"plans"/cases.name))
    stage, = plan.stages
    assert stage.args[2:4] == ("--source", "/bench/source/workbench/research/experiments")
    monkeypatch.setattr(host.ScreenedSim, "__init__", lambda self, *args: None)
    executor = bench._executor(host, {}, plan, physical)
    paths = executor.command.__globals__["source_closure"](stage.module, "workbench.research.support.worker")
    assert set(paths) == {worker, folder}
    assert folder == Path(plan.inputs["research"])
    assert folder/"go2_gen2_teacher_run.py" in compose.source_closure(stage.module)
    assert folder not in compose.source_closure(stage.module)
    (folder/"go2_flat_ab.py").write_text("# changed")
    with pytest.raises(ValueError, match="closure"):
        bench._executor(host, {}, plan, physical)


def test_fixed_actor_and_public_panel(trial, monkeypatch):
    root = host.ROOT.parent/"teacher12352d2h"
    host.ROOT.rename(root)
    monkeypatch.setattr(host, "ROOT", root)
    actor = root.parent/"jobs-brake780-dr226102/optimized/work/trials/results/dr226102-v10.npz"
    actor.parent.mkdir(parents=True)
    actor.write_bytes(b"v10")
    monkeypatch.setitem(bench.V10, 226102, bench.pin(actor))
    rows = [dict(row("actor-teacher-H-"+n), robust=dict(
        path=str(actor), sha256=bench.pin(actor))) for n in bench.DRIVES]
    assert bench._inputs(host, rows) == ("go2_gen2_run", {"dr226102_v10": str(actor)},
                                        [r["name"] for r in rows])
    (root/"plans/d2.json").write_text(json.dumps(rows))
    plan, _, _, _ = bench.plan_for(host, bench.pin(root/"plans/d2.json"))
    assert plan.stages[0].args[2:4] == ("--source", "{research}")
    with pytest.raises(ValueError, match="student panel"):
        bench._inputs(host, rows[::-1])
    with pytest.raises(ValueError, match="public"):
        bench._inputs(host, rows[:-1]+[dict(rows[-1], split="sealed")])
    actor.write_bytes(b"other")
    with pytest.raises(ValueError, match="actor"):
        bench._inputs(host, rows)


def evidence(folder, data):
    (folder/"results").mkdir(parents=True)
    path = folder/"results"/(data["check"]["name"]+".npz")
    with zipfile.ZipFile(path, "x") as out:
        for name in ("case", "rows", "write"):
            out.writestr(name+".npy", b"synthetic")
    host.write_json(folder/"receipt.json", dict(accepted=True, scope="collection only, no motion verdict",
                    input=data["check"], train=False, promote=False, files={path.name:bench.pin(path)}))
    return path


def test_receipt_binds_exact_clock_and_archive(trial, tmp_path):
    _, data = trial
    names = [data["check"]["name"]]
    path = evidence(tmp_path, data)
    assert bench.receipt(host, tmp_path, data, names)[path.name] == bench.pin(path)
    with pytest.raises(ValueError, match="clock"):
        bench.receipt(host, tmp_path, dict(data, check={}), names)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="bytes"):
        bench.receipt(host, tmp_path, data, names)


def test_acquire_with_gpu1_lock_and_immutable_job(trial, monkeypatch):
    cases, data = trial
    root = host.ROOT
    monkeypatch.setattr(bench, "_reference", lambda *_: {})
    monkeypatch.setattr(host, "ScreenedSim", lambda *_: object())
    monkeypatch.setattr(bench.os.path, "samefile", lambda fd, path: fd == 8 and path.name == "go2-gen2-gpu1.lock")
    locks = []
    monkeypatch.setattr(bench.fcntl, "flock", lambda fd, flags: locks.append(fd))
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: host.GPU)
    monkeypatch.setattr(bench.shutil, "disk_usage", lambda *_: SimpleNamespace(free=10*2**30))
    monkeypatch.setattr(host.dispatch, "watch_space", lambda job, stop: stop.wait())
    monkeypatch.setattr(host, "check_engine", lambda *_: bench.ENGINE_AUDIT)
    monkeypatch.setattr(host, "verify", lambda path: host.read(path/"manifest.json"))

    def run(plan, path, executor):
        evidence(path/"work/trials", data)
        proof = dict(roles=dict(sim=dict(image_id=host.IMAGE)), gpu_uuid=host.GPU,
                     configured_sim_image=host.IMAGE, reference_sim_image=host.PRIOR,
                     rehost=dict(trial=root.name, image=host.IMAGE, build=host.BUILD, engine=host.ENGINE))
        host.write_json(path/"manifest.json", dict(complete=True, accepted=True, executor=proof,
                        inputs={k:host.inventory(Path(p)) for k,p in plan.inputs.items()}))

    monkeypatch.setattr(host, "run", run)
    args = host, bench.pin(cases), bench.source_pin(root), False
    verified = bench.execute(*args)
    assert locks == [8]
    assert host.read(root.parent/("jobs-"+root.name)/"state.json")["verified"] == verified
    with pytest.raises(FileExistsError):
        bench.execute(*args)
