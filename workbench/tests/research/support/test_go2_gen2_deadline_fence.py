"""All command, process and time probes are fake. No live Docker calls."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from workbench.research.support import go2_gen2_deadline_fence as f


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def owned(tmp_path, monkeypatch):
    root = tmp_path/"diagnostics/go2-gen2-v2/v2-deadline968"
    top = tmp_path/"diagnostics/go2-gen2-v2-field413"
    for key, path in (("PREFIX", tmp_path), ("ROOT", root), ("TOP", top)):
        monkeypatch.setattr(f, key, path)
    pin = dict(project=f.PROJECT, context=f.CONTEXT, engine_id=f.ENGINE)
    put(tmp_path/"install-ownership.json",
        dict(prefix_realpath=str(tmp_path), install_uuid=f.INSTALL, docker=pin))
    trial = "fit9962u3-dr226102-quiet"
    folder = root/"v2-fit9962u3"
    run = top/f"jobs-{trial}"/"optimized"
    token, cid = "12"*16, "47"*32
    name = f"elesim-bench-{token[:16]}-d2"
    job = dict(gpu=2, uuid=f.GPU, kit=folder.name, trials=[trial])
    request = put(folder/"job.json", job)
    put(folder/"intent.json", dict(pid=64071, token="314377192", request=request))
    put(folder/"pid.json", dict(pid=64083, token="314377202"))
    # An orphan may still exist even after a supervisor receipt was written.
    put(folder/"result.json", dict(state="verified"))
    put(root/"v2-peer"/"job.json", dict(gpu=1))
    put(root/"v2-peer"/"intent.json", {})
    item = dict(name=name, image=f.IMAGE, id=cid, gpu_uuid=f.GPU)
    resources = run/"control/resources.json"
    put(resources, dict(bench_id=token, resources=[item]))
    labels = {"io.elesim.install_uuid":f.INSTALL, "io.elesim.bench_id":token,
              "io.elesim.role":"sim", "com.docker.compose.project":f.PROJECT}
    state = dict(Pid=10001, StartedAt="2026-12-29T23:44:33.01200Z", Running=True)
    obj = dict(Id=cid, Name="/"+name, Image=f.IMAGE,
               Config=dict(User=f"{os.getuid()}:1003", Labels=labels),
               State=state, HostConfig=dict(NetworkMode="none", DeviceRequests=[dict(DeviceIDs=[f.GPU])]),
               Mounts=[dict(Type="bind", RW=True, Source=str(run/"work/trials"),
                            Destination="/bench/run/trials")])
    fixture = SimpleNamespace(now=f.LIMIT+25, folder=folder, resources=resources, image=obj,
                              active=True, events=[], locked=[], restarted=False)
    monkeypatch.setattr(f.time, "time", lambda:fixture.now)
    monkeypatch.setattr(f.time, "sleep", lambda s:setattr(fixture, "now", fixture.now+s))
    monkeypatch.setattr(f, "held", lambda paths:fixture.locked)
    monkeypatch.setattr(f, "process", lambda *a, **kw:False)

    def execute(*args, **kwargs):
        fixture.events.append(args)
        if args[0] == "/usr/bin/nvidia-smi":
            assert args[1:3] == ("-i","2")
            return f.GPU
        assert args[:3] == ("/usr/bin/docker", "--context", f.CONTEXT)
        cmd = args[3:]
        if cmd[0] == "info":
            return f.ENGINE
        if cmd[:2] == ("container", "ls"):
            others = "elesim-bench-unrelated-d2 " + "e"*64
            return others + (f"\n{fixture.name} {cid}" if fixture.active else "")
        if cmd == ("container", "inspect", cid):
            out = json.dumps([fixture.image])
            if fixture.restarted:
                fixture.image["State"]["Pid"] += 1
            return out
        assert cmd == ("container", "stop", "--time", "5", cid)
        fixture.active = False
        return cid
    fixture.name = name
    monkeypatch.setattr(f, "_exec", execute)
    return fixture


def test_diagnostic_does_not_change_files_or_stop(tmp_path, owned):
    before = sorted(tmp_path.rglob("*"))
    result = f.audit()
    assert result["active"] and not result["errors"]
    assert sorted(tmp_path.rglob("*")) == before
    assert owned.active and not any("stop" in e for e in owned.events)


def test_two_clean_sweeps_and_exact_id_only(owned):
    assert f.monitor()
    assert (f.ROOT/"STOP2").is_file()
    assert not (f.ROOT/"STOP1").exists() and not (f.ROOT/"STOP").exists()
    assert [e[-1] for e in owned.events if "stop" in e] == ["47"*32]
    assert sum("ls" in e for e in owned.events) == 3


@pytest.mark.parametrize("stage,allow", [("arm", True), ("arm2", False), ("other", False)])
def test_arm_requires_exact_registered_stage(owned, stage, allow):
    resources = json.loads(owned.resources.read_text())
    owned.name = owned.name.removesuffix("d2") + stage
    resources["resources"][0]["name"] = owned.name
    owned.image["Name"] = "/" + owned.name
    put(owned.resources, resources)
    report = f.audit(release=True)
    assert bool(report["errors"]) != allow
    assert bool(report["stopped"]) == allow


@pytest.mark.parametrize("time", [-1, 300, 600])
def test_expired_or_early_never_stops_or_creates_marker(owned, time):
    owned.now = f.LIMIT+time
    with pytest.raises(ValueError):
        f.monitor()
    assert not owned.events and not (f.ROOT/"STOP2").exists()


@pytest.mark.parametrize("field", ["image", "ID", "name", "uid", "project", "install", "token",
                                   "role", "gpu", "multiple", "source", "target", "read_only",
                                   "network", "pid", "restarted", "late", "unbound", "request"])
def test_changed_ownership_or_instance_never_stops(owned, field):
    obj = owned.image
    label = obj["Config"]["Labels"]
    requests = obj["HostConfig"]["DeviceRequests"]
    mount = obj["Mounts"][0]
    if field == "image":
        obj["Image"] = "different"
    elif field == "ID":
        obj["Id"] = "b"*64
    elif field == "name":
        obj["Name"] += "-peer"
    elif field == "uid":
        obj["Config"]["User"] = str(os.getuid()+1)
    elif field == "project":
        label["com.docker.compose.project"] = "other"
    elif field == "install":
        label["io.elesim.install_uuid"] = "other"
    elif field == "token":
        label["io.elesim.bench_id"] = "other"
    elif field == "role":
        label["io.elesim.role"] = "pilot"
    elif field == "gpu":
        requests[0]["DeviceIDs"] = ["GPU-other"]
    elif field == "multiple":
        requests.append(deepcopy(requests[0]))
    elif field == "source":
        mount["Source"] += "/elsewhere"
    elif field == "target":
        mount["Destination"] += "/elsewhere"
    elif field == "read_only":
        mount["RW"] = False
    elif field == "network":
        obj["HostConfig"]["NetworkMode"] = "host"
    elif field == "pid":
        obj["State"]["Pid"] = 0
    elif field == "restarted":
        owned.restarted = True
    elif field == "late":
        owned.now = f.END - 14
    elif field == "unbound":
        resource = json.loads(owned.resources.read_text())
        resource["resources"][0]["id"] = None
        put(owned.resources, resource)
    else:
        request = json.loads((owned.folder/"job.json").read_text())
        put(owned.folder/"job.json", dict(request, unregistered=True))
    report = f.audit(release=True)
    assert not report["clear"] and report["errors"]
    assert owned.active and not any("stop" in e for e in owned.events)


@pytest.mark.parametrize("command", ["info", "nvidia-smi", "ls"])
def test_bad_identity_and_missing_socket_fail_closed(owned, monkeypatch, command):
    current = f._exec

    def changed(*args, **kwargs):
        if command in args or args[0].endswith(command):
            if command == "ls":
                raise FileNotFoundError("no such socket")
            return "unrecognized"
        return current(*args, **kwargs)
    monkeypatch.setattr(f, "_exec", changed)
    with pytest.raises((ValueError, FileNotFoundError)):
        f.audit(release=True)
    assert owned.active


def test_lingering_lock_is_not_success(owned):
    owned.now = f.END-12
    owned.locked = ["go2-gen2-gpu2.lock"]
    owned.active = False
    assert not f.monitor()
    assert not any("stop" in e for e in owned.events)


def test_renamed_or_pending_job_cannot_look_clean(owned, monkeypatch):
    live = f.live
    monkeypatch.setattr(f, "live", lambda:{"other-name":owned.image["Id"]})
    assert f.audit(release=True)["errors"]
    monkeypatch.setattr(f, "live", live)
    owned.image["State"]["Running"] = False
    assert f.audit(release=True)["errors"]
    ls = next(e for e in owned.events if "ls" in e)
    assert "--all" in ls and "status=created" in ls
    assert not any("stop" in e for e in owned.events)


def test_new_job_appearing_on_second_observation_cancels_clear(owned, monkeypatch):
    owned.active = False
    command = f._exec

    def deferred(*args, **kwargs):
        if "ls" in args and sum("ls" in e for e in owned.events) == 1:
            owned.active = True
        return command(*args, **kwargs)
    monkeypatch.setattr(f, "_exec", deferred)
    assert f.monitor()
    assert sum("ls" in e for e in owned.events) == 4
    assert sum("stop" in e for e in owned.events) == 1


def test_session_command_and_start_token_checked_without_signals(tmp_path, monkeypatch):
    folder = tmp_path/"v2-run"
    monkeypatch.setattr(f, "ROOT", tmp_path)
    meta = dict(pid=64083, token="314377202")
    original = Path.stat
    path = Path("/proc/64083")

    def stat(p, *args, **kwargs):
        return SimpleNamespace(st_uid=os.getuid()) if p == path else original(p, *args, **kwargs)
    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "readlink", lambda p:tmp_path.parent/folder.name)
    monkeypatch.setattr(Path, "read_bytes", lambda p:b"bash\0run.sh\0")
    fields = ["S","64071","64083","64083"]+["0"]*15+["314377202"]
    monkeypatch.setattr(Path, "read_text", lambda p:"64083 (bash) "+" ".join(fields))
    assert f.process(folder, meta)
    assert not f.process(folder, dict(meta, token="314377203"))
    fields[3] = "99"
    with pytest.raises(ValueError, match="session"):
        f.process(folder, meta)
    fields[3] = "64083"
    monkeypatch.setattr(Path, "read_bytes", lambda p:b"bash\0unrelated.sh\0")
    with pytest.raises(ValueError, match="unexpected"):
        f.process(folder, meta)


def test_read_proc_locks_without_taking_the_lock(tmp_path, monkeypatch):
    path = tmp_path/"running2.lock"
    path.touch()
    st = path.stat()
    key = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    monkeypatch.setattr(Path, "read_text", lambda p:f"1: FLOCK ADVISORY WRITE 123 {key} 0 EOF\n")
    assert f.held([path]) == [path.name]
