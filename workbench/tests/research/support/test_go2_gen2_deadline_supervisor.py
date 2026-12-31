import argparse

import pytest

from workbench.research.support import go2_gen2_deadline_supervisor as q


def test_kst_window():
    now = q.epoch("2026-12-30T08:13:00")
    assert q.admission(2, 2400, now, 24*q.GIB, 4) == "expired"
    assert q.admission(1, 2400, now, 24*q.GIB, 4) == "ready"
    assert q.admission(2, 60, now, 8*q.GIB, 4) == "space"
    assert q.LIMIT[2] == q.epoch("2026-12-30T09:00:00")-300


def test_recover_approved_chain(tmp_path, monkeypatch):
    # Exercise a live lease even when this test runs after the campaign cutoff.
    monkeypatch.setitem(q.LIMIT, 2, q.time.time() + 600)
    root = tmp_path / "scheduler"
    root.mkdir()
    kit = tmp_path/"v2-smoke"
    kit.mkdir()
    (kit/"run.sh").write_text("echo 0 > run.rc\nsha256sum run.rc > review.ok\n")
    (kit/"files.sha256").write_text(q.pin(kit/"run.sh")+"  run.sh\n")
    args = argparse.Namespace(kit=kit.name, pin=q.pin(kit/"files.sha256"), trials=[], require=[],
                              priority=1, gpu=2, gib=1, seconds=65)
    q.register(root, args)
    assert q.eligible(root, dict(require=[kit.name])) == "waiting"
    folder = root/kit.name
    with pytest.raises(FileExistsError):
        q.register(root, args)
    monkeypatch.setattr(q, "verify_gpu", lambda g: None)
    monkeypatch.setattr(q, "admission", lambda *a: "ready")
    with q.lock(root/"running2.lock") as fd:
        with q.lock(root/"running2.lock") as second:
            assert second is None
        q.worker(root, folder, fd)
    assert q.eligible(root, dict(require=[kit.name])) == "ready"
    assert q.read(folder/"result.json")["state"] == "verified"
    (kit/"review.ok").write_text("tampered")
    assert q.eligible(root, dict(require=[kit.name])) == "corrupt"
    (root/"STOP2").touch()
    assert not q.dispatch(root, 2) and not q.stopped(root, 1)


def test_stale_job_never_repeated(tmp_path):
    kit = tmp_path / "v2-test"
    kit.mkdir()
    folder = tmp_path / "sched"/kit.name
    folder.mkdir(parents=True)
    q.save(folder/"job.json", dict(gpu=1, kit=kit.name, trials=[]))
    q.save(folder/"intent.json", {})
    q.dispatch(folder.parent, 1)
    assert q.read(folder/"result.json")["code"] == 125
    assert not (kit/"run.log").exists()


@pytest.mark.parametrize("broken", ["missing", "changed"])
def test_bad_input_does_not_starve_independent_work(tmp_path, monkeypatch, broken):
    root = tmp_path/"scheduler"
    root.mkdir()
    for i, name in enumerate(["v2-first", "v2-next"]):
        kit = tmp_path/name
        kit.mkdir()
        (kit/"run.sh").write_text("exit 0")
        (kit/"files.sha256").write_text(q.pin(kit/"run.sh")+"  run.sh\n")
        q.register(root, argparse.Namespace(kit=name,pin=q.pin(kit/"files.sha256"),
                   gpu=1,seconds=60,gib=1,priority=i,trials=[],require=[]))
    script = tmp_path/"v2-first"/"run.sh"
    if broken == "missing":
        script.unlink()
    else:
        script.write_text("exit 1")
    monkeypatch.setattr(q.time, "sleep", lambda seconds: None)
    with q.lock(root/"running1.lock") as fd:
        q.worker(root, root/"v2-first", fd)
    assert q.read(root/"v2-first/result.json")["code"] == 126
    assert not (root/"v2-first/intent.json").exists()
    monkeypatch.setattr(q, "admission", lambda *a: "ready")
    monkeypatch.setattr(q.time, "time", lambda: q.epoch("2026-12-30T05:00:00"))
    monkeypatch.setattr(q.subprocess, "Popen", lambda *a, **kw: argparse.Namespace(pid=100))
    q.dispatch(root, 1)
    assert q.read(root/"lane1.json")["dispatch"] == "v2-next"


def test_guard_rechecks_under_lock_and_recovers_transient_loss(tmp_path):
    from workbench.research.support.go2_gen2_deadline_queue_guard import inspect
    root = tmp_path/'scheduler'
    root.mkdir()
    kit = tmp_path/'v2-guard'
    kit.mkdir()
    path = kit/'run.sh'
    path.write_text('echo ok')
    (kit/'files.sha256').write_text(q.pin(path)+'  run.sh\n')
    q.register(root, argparse.Namespace(kit=kit.name, pin=q.pin(kit/'files.sha256'),
               gpu=1, seconds=60, gib=1, priority=1, trials=[], require=[]))
    result = root/kit.name/'result.json'
    path.write_text('changed')
    first = inspect(q, root, 1, [kit.name], {})
    assert not result.exists()
    with q.lock(root/'running1.lock'):
        inspect(q, root, 1, [kit.name], first)
        assert not result.exists()
    path.write_text('echo ok')
    assert inspect(q, root, 1, [kit.name], first) == {}
    assert not result.exists()
    path.write_text('changed')
    strikes = inspect(q, root, 1, [kit.name], {})
    inspect(q, root, 1, [kit.name], strikes)
    assert q.read(result)['code'] == 126
    assert not (root/kit.name/'intent.json').exists()


def test_late_registration_and_damaged_peer(tmp_path):
    from workbench.research.support.go2_gen2_deadline_queue_guard import sweep
    root = tmp_path/'queue'
    (root/'v2-bad').mkdir(parents=True)
    (root/'v2-bad/job.json').write_text('{')
    now = q.LIMIT[2] + 1
    assert sweep(q, root, {}, now)['counts'] == {}
    for gpu in (1, 2):
        kit = tmp_path/f'v2-new{gpu}'
        kit.mkdir()
        script = kit/'run.sh'
        script.write_text('exit 0')
        (kit/'files.sha256').write_text(q.pin(script)+'  run.sh\n')
        q.register(root, argparse.Namespace(kit=kit.name, pin=q.pin(kit/'files.sha256'),
                   gpu=gpu,seconds=60,gib=1,priority=1,trials=[],require=[]))
        script.unlink()
    first = sweep(q, root, {}, now)
    assert set(first['errors']) == {'v2-bad'}
    assert first['pending'] == {'v2-new1':'input_error'}
    assert sweep(q, root, first['strikes'], now)['pending'] == {'v2-new1':'quarantined'}
    assert not (root/'v2-new2/result.json').exists()


def test_incomplete_request_and_bad_parent_do_not_block_sibling(tmp_path, monkeypatch):
    root = tmp_path/'queue'
    root.mkdir()
    for name in ('v2-partial', 'v2-parent', 'v2-child', 'v2-good'):
        kit = tmp_path/name
        kit.mkdir()
        (kit/'run.sh').write_text('exit 0')
        (kit/'files.sha256').write_text(q.pin(kit/'run.sh')+'  run.sh\n')
        q.register(root, argparse.Namespace(kit=name,pin=q.pin(kit/'files.sha256'),
                   gpu=1,seconds=60,gib=1,priority=1,trials=[],
                   require=['v2-parent'] if name == 'v2-child' else []))
    partial = root/'v2-partial/job.json'
    q.save(partial, dict(q.read(partial), priority=None))
    (root/'v2-parent/result.json').write_text('{')
    monkeypatch.setattr(q.time, 'time', lambda: q.LIMIT[1]-3600)
    monkeypatch.setattr(q, 'admission', lambda *args: 'ready')
    monkeypatch.setattr(q.subprocess, 'Popen', lambda *a, **kw: argparse.Namespace(pid=101))
    q.dispatch(root, 1)
    state = q.read(root/'lane1.json')
    assert state['dispatch'] == 'v2-good'
    assert all(state['jobs'][k] == 'corrupt' for k in ('v2-partial','v2-parent','v2-child'))


@pytest.mark.parametrize("broken", [b'{', b'{"pid":false,"token":"213"}', b'null', None])
def test_orphan_receipt_quarantine_requires_released_lane(tmp_path, monkeypatch, broken):
    root = tmp_path/"queue"
    root.mkdir()
    for i, name in enumerate(("v2-damaged", "v2-good")):
        kit = tmp_path/name
        kit.mkdir()
        (kit/"run.sh").write_text("exit 0")
        (kit/"files.sha256").write_text(q.pin(kit/"run.sh")+"  run.sh\n")
        q.register(root, argparse.Namespace(kit=name,pin=q.pin(kit/"files.sha256"),
                   gpu=1,seconds=60,gib=1,priority=i,trials=[],require=[]))
    folder = root/"v2-damaged"
    q.save(folder/"intent.json", {})
    if broken is not None:
        (folder/"pid.json").write_bytes(broken)
    (tmp_path/"v2-damaged/run.rc").write_bytes(b"0" if broken else b"\xff")
    monkeypatch.setattr(q.time, "time", lambda: q.LIMIT[1]-3600)
    monkeypatch.setattr(q, "admission", lambda *args: "ready")
    monkeypatch.setattr(q.subprocess, "Popen", lambda *a, **kw: argparse.Namespace(pid=101))
    with q.lock(root/"running1.lock"):
        q.dispatch(root, 1)
        assert not (folder/"result.json").exists()
        assert "dispatch" not in q.read(root/"lane1.json")
    monkeypatch.setattr(q, "resources", lambda *a, **kw: ["still-running"])
    q.dispatch(root, 1)
    assert not (folder/"result.json").exists()
    monkeypatch.setattr(q, "resources", lambda *a, **kw: [])
    q.dispatch(root, 1)
    assert q.read(folder/"result.json")["code"] == 125
    assert q.read(root/"lane1.json")["dispatch"] == "v2-good"


def test_failed_ancestor_cannot_keep_descendants_waiting(tmp_path):
    for name, deps in [('v2-a', []), ('v2-b', ['v2-a']), ('v2-c', ['v2-b', 'v2-later'])]:
        (tmp_path/name).mkdir()
        q.save(tmp_path/name/'job.json', dict(require=deps))
    job = dict(require=['v2-c'])
    assert q.eligible(tmp_path, job) == 'waiting'
    q.save(tmp_path/'v2-a/job.json', job)
    assert q.eligible(tmp_path, job) == 'corrupt'
    q.save(tmp_path/'v2-a/result.json', dict(state='failed'))
    assert q.eligible(tmp_path, job) == 'blocked'
    assert q.eligible(tmp_path, dict(require=[])) == 'ready'


def test_recover_only_pinned_lane_without_owner_before_fence(tmp_path, monkeypatch):
    from workbench.research.support import go2_gen2_deadline_recover as r
    launched = []
    now = q.LIMIT[2]-600
    monkeypatch.setattr(q.time, 'time', lambda: now)
    monkeypatch.setattr(q, 'verify_gpu', lambda g: None)
    monkeypatch.setattr(r.subprocess, 'Popen', lambda args, **kw: launched.append(args))
    monkeypatch.setattr(q, 'check', lambda *args: None)
    def run(g, at=now):
        return r.recover(tmp_path, tmp_path, 'pin', g, at)
    with q.lock(tmp_path/'owner1.lock'):
        assert run(1) == 'locked'
    assert run(2, q.LIMIT[2]) == 'closed'
    (tmp_path/'STOP2').touch()
    assert run(2) == 'closed'
    (tmp_path/'lane1.json').write_text('{')
    assert run(1) == 'launched'
    assert len(launched) == 1 and launched[0][-2:] == ['serve','1']
    assert str(q.SELF) in launched[0]


def test_nonzero_shell_then_success_without_parent_replay(tmp_path, monkeypatch):
    root = tmp_path/"queue"
    root.mkdir()
    monkeypatch.setattr(q, "verify_gpu", lambda gpu: None)
    monkeypatch.setattr(q.time, "time", lambda: q.LIMIT[1]-3600)
    monkeypatch.setattr(q.shutil, "disk_usage", lambda path: argparse.Namespace(free=32*q.GIB))
    for i, name in enumerate(("v2-bad", "v2-linked", "v2-independent")):
        kit = tmp_path/name
        kit.mkdir()
        (kit/"run.sh").write_text("exit 42\n" if not i else
                                 "echo 0 > run.rc\nsha256sum run.rc > review.ok\n")
        (kit/"files.sha256").write_text(q.pin(kit/"run.sh")+"  run.sh\n")
        q.register(root, argparse.Namespace(kit=name, pin=q.pin(kit/"files.sha256"),
                   gpu=1, seconds=60, gib=1, priority=i, trials=[],
                   require=["v2-bad"] if i == 1 else []))
    launches = []
    original = q.subprocess.Popen

    def launch(args, **kwargs):
        if args[0] != q.sys.executable:
            return original(args, **kwargs)
        folder = q.Path(args[-2])
        launches.append(folder.name)
        q.worker(root, folder, int(args[-1]))
        return argparse.Namespace(pid=123)

    monkeypatch.setattr(q.subprocess, "Popen", launch)
    for _ in range(3):
        q.dispatch(root, 1)
    assert launches == ["v2-bad", "v2-independent"]
    assert q.read(root/"v2-bad/result.json")["code"] == 42
    assert q.read(root/"lane1.json")["jobs"] == {
        "v2-bad": "failed", "v2-linked": "blocked", "v2-independent": "verified"}


def test_damaged_resource_requires_independent_mount_check(tmp_path, monkeypatch):
    root = tmp_path/"campaign/queue"
    root.mkdir(parents=True)
    for i, name in enumerate(("v2-orphan", "v2-next")):
        kit = root.parent/name
        kit.mkdir()
        (kit/"run.sh").write_text("exit 0")
        (kit/"files.sha256").write_text(q.pin(kit/"run.sh")+"  run.sh\n")
        q.register(root, argparse.Namespace(kit=name, pin=q.pin(kit/"files.sha256"),
                   gpu=1, seconds=60, gib=1, priority=i, trials=[name], require=[]))
    folder = root/"v2-orphan"
    q.save(folder/"intent.json", {})
    run = tmp_path/"go2-gen2-v2-field413/jobs-v2-orphan/optimized"
    (run/"control").mkdir(parents=True)
    (run/"control/resources.json").write_text("{")
    monkeypatch.setattr(q.time, "time", lambda: q.LIMIT[1]-3600)
    monkeypatch.setattr(q, "admission", lambda *args: "ready")
    monkeypatch.setattr(q.subprocess, "Popen", lambda *a, **kw: argparse.Namespace(pid=101))
    def inspect(cmd, **kwargs):
        assert cmd[2] in ("ls", "inspect")
        return argparse.Namespace(stdout="id" if cmd[2]=="ls" else mounts)
    monkeypatch.setattr(q.subprocess, "run", inspect)
    for mounts in ("", "?", q.json.dumps([{"Source": str(run/"work/trials")}])):
        q.dispatch(root, 1)
        assert not (folder/"result.json").exists()
        assert "dispatch" not in q.read(root/"lane1.json")
    mounts = "[]"
    with q.lock(root/"running1.lock"):
        q.dispatch(root, 1)
        assert not (folder/"result.json").exists()
    q.dispatch(root, 1)
    assert q.read(folder/"result.json")["phase"] == "resources"
    assert q.read(root/"lane1.json")["dispatch"] == "v2-next"
