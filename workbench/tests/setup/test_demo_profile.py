"""Offline profile checks never import a selected installation or its application wheels."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pytest

from elesim_setup import demo_profile as demo


ROOT = Path(__file__).resolve().parents[3]


def test_candidate_15_offline_package_recovery(tmp_path, monkeypatch):
    """Exercise recovery from a verified copy, without Git, installed apps or a daemon."""
    location = os.environ.get("ELESIM_DEMO_OFFLINE_SOURCE")
    if not location:
        pytest.skip("set ELESIM_DEMO_OFFLINE_SOURCE to the reviewed checkout containing dist/candidate-15")
    source = Path(location).absolute()
    package = source / "dist/candidate-15"
    def reject(*args, **kwargs):
        pytest.fail("package recovery must not start a process or connect to the network")
    monkeypatch.setattr(subprocess, "Popen", reject)
    monkeypatch.setattr(socket.socket, "connect", reject)
    def verify(root, bundle):
        return demo.verify(root, package=bundle, profile=demo.PROFILE, revision=demo.REVISION)

    before = verify(source, package)
    assert before["package_id"] == "149e535bf462136d33b1"
    with TemporaryDirectory(dir=tmp_path) as directory:
        private = Path(directory)
        backup = private / "backup"
        isolated = private / "inputs"
        for name in ("payload", "installer/demo", "installer/__init__.py", "demo", "demo.example.yaml",
                     "README.md", "docs/demo-deployment.md"):
            src, dst = source / name, isolated / name
            if src.is_dir():
                shutil.copytree(src, dst, symlinks=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        assert not (isolated / ".git").exists()
        shutil.copytree(package, backup, symlinks=True)
        assert verify(isolated, backup) == before
        for index, relative in enumerate(("roles/pilot/config/runtime.yaml", "installer/demo/demo-entry")):
            damaged = shutil.copytree(backup, private / f"damaged-{index}")
            changed = damaged / relative
            changed.write_bytes(changed.read_bytes() + b"\n# altered offline\n")
            manifest = damaged / "manifest.json"
            record = json.loads(manifest.read_bytes())
            record["files"][relative] = sha256(changed.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(record))
            assert record["dirty"] is False and record["revision"] == demo.REVISION
            with pytest.raises(ValueError, match="configuration, assets or installer changed"):
                verify(isolated, damaged)
        restored = shutil.copytree(backup, private / "restored")
        assert verify(isolated, restored) == before
        assert (restored / "manifest.json").read_bytes() == (backup / "manifest.json").read_bytes()
    assert verify(source, package) == before


def test_main_d100_anchors_reproduce_exhibition_sample_332():
    q = demo._calibrated_path(ROOT)
    assert q.shape == (2001, 4)
    assert sha256(q.tobytes()).hexdigest() == demo._FORWARD
    assert sha256(q[::-1].tobytes()).hexdigest() == demo._RETURN
    assert (q[1469:] == q[-1]).all()


def test_explicit_profile_and_known_source_required(tmp_path):
    demo.require_standard_source(ROOT)
    with pytest.raises(ValueError, match="unsupported"):
        demo.verify(tmp_path, revision=demo.REVISION, profile="demo")
    with pytest.raises(ValueError, match="unsupported"):
        demo.verify(tmp_path, revision="a" * 40, profile=demo.PROFILE)
    for path in ("demo.example.yaml", "payload/runtime/common/protocol/elesim_protocol/demo.py"):
        marker = tmp_path / path
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        with pytest.raises(ValueError, match="standalone"):
            demo.require_standard_source(tmp_path)
        marker.unlink()
    linked = tmp_path / "payload"
    (linked / "foreign").symlink_to(tmp_path / "setup.py")
    with pytest.raises(ValueError, match="unsupported demo file"):
        demo.verify(tmp_path, revision=demo.REVISION, profile=demo.PROFILE)


def _wheel(root, role, entry, *, version="0.3.0", changed=False):
    name = "elesim_" + entry
    info = name + "-0.3.0.dist-info"
    file = root / "roles" / role / "wheels" / (name + "-0.3.0-py3-none-any.whl")
    file.parent.mkdir(parents=True, exist_ok=True)
    data = {
        info + "/METADATA": (f"Name: elesim-{entry}\nVersion: {version}\n"
                             "Requires-Dist: elesim-protocol==0.3.0\n").encode(),
        info + "/WHEEL": b"Wheel-Version: 1.0\nTag: py3-none-any\n",
        name + "/demo.py": b"unexpected" if changed else b"raise RuntimeError('must not import')",
    }
    with ZipFile(file, "w") as archive:
        for key, value in data.items():
            archive.writestr(key, value)
    return file, demo._identity({k:sha256(v).hexdigest() for k,v in data.items()})


def _record(root, **change):
    files = demo._inventory(root, ("roles",))
    record = dict(format=1, revision=demo.REVISION, dirty=False, files=files)
    record.update(change)
    (root / "manifest.json").write_text(json.dumps(record))
    return demo._identity(record)[:20]


@pytest.fixture
def package(tmp_path, monkeypatch):
    root = tmp_path / "package"
    source = tmp_path / "src"
    protocol = None
    for role in demo.ROLES:
        for app in (role, "protocol"):
            folder = demo._project(source, app) / f"elesim_{app}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "demo.py").write_bytes(b"raise RuntimeError('must not import')")
            path, expected = _wheel(root, role, app)
            if app == "protocol":
                protocol = protocol or path.read_bytes()
                path.write_bytes(protocol)
            monkeypatch.setitem(demo._WHEELS, app, expected)
    monkeypatch.setattr(demo, "_PACKAGE", demo._identity({}))
    return root, source


def test_package_verifies_every_role_and_clean_receipt(package):
    root, source = package
    expected = _record(root)
    assert demo._check_package(root, source) == expected
    _record(root, dirty=True)
    with pytest.raises(ValueError, match="manifest"):
        demo._check_package(root, source)


@pytest.mark.parametrize("mutation,error", [({"version":"0.4.0"}, "metadata"), ({"changed":True}, "source")])
def test_rehashed_package_cannot_relabel_a_wheel(package, mutation, error):
    root, source = package
    _wheel(root, "sim", "sim", **mutation)
    _record(root)
    with pytest.raises(ValueError, match=error):
        demo._check_package(root, source)


@pytest.fixture
def request_plan(tmp_path):
    config = tmp_path / "site.yaml"
    config.write_text(
        "scenario: cylinder_100\nnetwork: tailscale\nsecurity: sros2\nsim_gpu: 2\n"
        "hosts: {ui: 100.64.1.1, pilot: 100.64.1.2, sim: 100.64.1.2, robot: 100.64.1.3}\n"
    )
    config.chmod(0o600)
    return dict(source=tmp_path / "source", package=tmp_path / "candidate", profile=demo.PROFILE,
                revision=demo.REVISION, prefix=tmp_path / "fresh", config=config, host="ui")


@pytest.mark.parametrize("marker", ["install-state.json", "install-ownership.json", "owner.json"])
def test_legacy_installation_cannot_be_adopted(request_plan, marker):
    target = request_plan["prefix"]
    target.mkdir()
    (target / marker).write_bytes(b"retained")
    with pytest.raises(ValueError, match="new child"):
        demo.plan(**request_plan)
    with pytest.raises(ValueError, match="overlaps"):
        demo.plan(**dict(request_plan, prefix=target / "subfolder"))
    assert (target / marker).read_bytes() == b"retained" and not (target / "subfolder").exists()


@pytest.mark.parametrize("host,roles", [("ui", ["ui"]), ("compute", ["pilot","sim"])])
def test_read_only_plan_pins_the_simulation_mode(request_plan, monkeypatch, host, roles):
    def verified(source, *, revision, profile, package):
        assert (revision, profile, package) == (demo.REVISION, demo.PROFILE, request_plan["package"])
        return {"package_id":"a"*20}
    monkeypatch.setattr(demo, "verify", verified)
    result = demo.plan(**dict(request_plan, host=host))
    prefix = request_plan["prefix"]
    assert not prefix.exists() and not result["host_verified"] and not result["native_robot"]
    assert result["system_id"] == "elesim_demo_sim" and result["domain"] == 44
    assert result["adapter_version"] == 1 and result["sim_gpu"] == 2
    assert set(result["entries"]) == set(roles)
    assert result["security"]["enclaves"] == {r:f"/elesim_demo/{r}" for r in roles}
    assert result["commands"]["up"] == [
        str(prefix / "demo"), "--prefix", str(prefix), "--config", str(request_plan["config"]),
        "up", "--sim-only", *roles,
    ]
    assert "100.64." not in json.dumps(result)
    if host == "compute":
        assert "--demo" in result["entries"]["sim"]


@pytest.mark.parametrize("setting", ["robot: {}\n", "network: lan\n", "sim_only: false\n"])
def test_plan_refuses_physical_or_conflicting_site_settings(request_plan, setting):
    path = request_plan["config"]
    path.write_text(path.read_text() + setting)
    with pytest.raises(ValueError, match="site setting|Sim-only"):
        demo.plan(**request_plan)
    assert not request_plan["prefix"].exists()


def test_plan_never_uses_unverified_source(request_plan):
    request_plan["source"].mkdir()
    with pytest.raises((FileNotFoundError, ValueError)):
        demo.plan(**request_plan)
    assert not request_plan["prefix"].exists()


@pytest.fixture
def reviewed(package, request_plan, monkeypatch):
    """A review fixture with synthetic wheels and a launcher that must never be executed."""
    root, src = package
    (root / "demo").write_bytes(b"do not run")
    (root / "demo").chmod(0o700)
    monkeypatch.setattr(demo, "_PACKAGE", demo._identity(demo._inventory(root, ("demo",))))
    files = demo._inventory(root, (".",))
    (root / "manifest.json").write_text(json.dumps(dict(format=1, revision=demo.REVISION, dirty=False, files=files)))
    (src / "installer/demo").mkdir(parents=True)
    (src / "docs").mkdir()
    for name in ("installer/__init__.py", "demo", "demo.example.yaml", "README.md", "docs/demo-deployment.md"):
        (src / name).touch()
    monkeypatch.setattr(demo, "_SOURCE", demo._identity(demo._inventory(src, (".",))))
    monkeypatch.setattr(demo, "_d100", lambda _: dict(point=332))
    return dict(request_plan, package=root, source=src, proof_id="9" * 32)


@pytest.fixture
def stage(monkeypatch):
    """Construct the standalone installer layout locally and emulate only read-only Docker calls."""
    def create(req, host):
        owner = ("1" if host == "ui" else "2") * 32
        roles = ["ui"] if host == "ui" else ["sim", "pilot"]
        prefix = req["prefix"].with_name("candidate-" + host)
        key = demo._identity(demo._record(req["package"] / "manifest.json"))[:20]
        version = prefix / "versions" / key
        shutil.copytree(req["package"], version / "bundle", symlinks=True)
        (prefix / "current").symlink_to("versions/" + key)
        (prefix / "demo").symlink_to("current/bundle/demo")
        (prefix / ".operation.lock").touch()
        engine = {"context":"default", "id":"abcdef-" + owner}
        info = dict(owner=owner, format=1, uid=os.geteuid(), engine=engine, prefix=str(prefix))
        (prefix / "owner.json").write_text(json.dumps(info))
        images, pins = {}, {}
        for role in roles:
            project = f"elesim-demo-{owner[:12]}-{role}"
            ref = f"{project}:{key}"
            base = "sha256:" + sha256(role.encode()).hexdigest()
            image = "sha256:" + sha256(ref.encode()).hexdigest()
            pins[role] = dict(ref=ref, id=image, base_id=base, base_fingerprint="a"*64)
            images[base] = dict(Id=base, RootFS={"Layers":[base]}, Config={"Labels":{
                "com.docker.compose.service": role, "io.elesim.build_fingerprint": "a"*64,
                "io.elesim.install_uuid": "42c8a041-94eb-4773-b04b-ac5e7623ca79",
            }})
            labels = {"io.elesim.demo.owner": owner, "io.elesim.demo.release": key, "io.elesim.demo.role": role,
                      "io.elesim.install_uuid": owner, "io.elesim.build_fingerprint": key,
                      "com.docker.compose.project": project, "com.docker.compose.service": role}
            images[ref] = dict(Id=image, RootFS={"Layers":[base, image]},
                               Config={"Labels":labels, "Entrypoint":["/usr/local/bin/elesim-demo"]})
        state = dict(owner=owner, release=key, roles=roles, images=pins)
        (version / "installed.json").write_text(json.dumps(state))
        socket = "unix:///var/run/docker.sock"
        calls = []
        def fake(command, **kwargs):
            calls.append(command)
            assert "DOCKER_CONTEXT" not in kwargs["env"] and "DOCKER_HOST" not in kwargs["env"]
            if command == ["docker", "context", "show"]:
                value = "default"
            elif command == ["docker", "context", "inspect", "default", "--format", "{{.Endpoints.docker.Host}}"]:
                value = engine.get("endpoint", socket)
            elif command == ["docker", "--host", socket, "info", "--format", "{{.ID}}"]:
                value = engine["id"]
            else:
                assert command[:-1] == ["docker", "--host", socket, "image", "inspect"]
                value = json.dumps([images[command[-1]]])
            return subprocess.CompletedProcess(command, 0, stdout=value)
        monkeypatch.setattr(subprocess, "run", fake)
        return dict(req, prefix=prefix, host=host, owner=owner), version, engine, images, calls
    return create


def _compare_inputs(req, tmp_path):
    return dict(source=req["source"], package=req["package"], profile=demo.PROFILE, revision=demo.REVISION,
                proof_id=req["proof_id"], ui=tmp_path / "ui.json", compute=tmp_path / "compute.json")


def test_read_only_receipts_across_two_sites(stage, reviewed, tmp_path, capsys):
    inputs = _compare_inputs(reviewed, tmp_path)
    args = [str(inputs["source"]), "--package", str(inputs["package"]), "--revision", demo.REVISION,
            "--profile", demo.PROFILE, "--proof-id", reviewed["proof_id"]]
    for host in ("ui", "compute"):
        if host == "compute":
            cfg = reviewed["config"]
            cfg.write_text(cfg.read_text().replace("100.64.1.3", "100.64.1.4") + "desktop_install: /other\n")
        req, version, _, _, _ = stage(reviewed, host)
        before = demo._inventory(version, (".",))
        demo.main([*args, "--installed", "--host", host, "--prefix", str(req["prefix"]), "--config",
                   str(req["config"]), "--owner", req["owner"]])
        receipt = capsys.readouterr().out
        assert "100.64." not in receipt and "unix:" not in receipt and "/other" not in receipt
        assert demo._inventory(version, (".",)) == before
        assert (req["prefix"] / "current").resolve() == version
        inputs[host].write_text(receipt)
    demo.main([*args, "--compare", str(inputs["ui"]), str(inputs["compute"])])
    proof = json.loads(capsys.readouterr().out)
    assert proof["compatible"] and not proof["runtime_verified"] and not proof["scoped_activation"]
    assert set(proof["images"]) == {"ui", "pilot", "sim"}


@pytest.mark.parametrize("change", ["owner", "current", "bundle", "robot", "legacy", "linked", "busy"])
def test_reject_changed_standalone_state_before_engine(stage, reviewed, change):
    import fcntl
    req, version, _, _, calls = stage(reviewed, "ui")
    root = req["prefix"]
    state = version / "installed.json"
    with (root / ".operation.lock").open() as lock:
        if change == "owner":
            req["owner"] = "8"*32
        elif change == "current":
            (root / "current").unlink()
            (root / "current").symlink_to(version)
        elif change == "bundle":
            (version / "bundle/demo").write_text("altered")
        elif change == "robot":
            state.write_text(json.dumps(dict(demo._record(state), roles=["ui","robot"])))
        elif change == "legacy":
            (root / "install-ownership.json").write_text("{}")
        elif change == "linked":
            target = state.rename(version / "other.json")
            state.symlink_to(target)
        elif change == "busy":
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises((ValueError, BlockingIOError)):
            demo.installed(**req)
    assert not calls


@pytest.mark.parametrize("change", ["remote", "id", "engine", "owner", "entry", "layers", "base"])
def test_reject_docker_drift(stage, reviewed, change):
    req, version, engine, images, calls = stage(reviewed, "ui")
    pin = demo._record(version / "installed.json")["images"]["ui"]
    image = images[pin["ref"]]
    if change == "remote":
        engine["endpoint"] = "ssh://outside"
    elif change == "id":
        image["Id"] = pin["base_id"]
    elif change == "engine":
        engine["id"] = "another"
    elif change == "owner":
        image["Config"]["Labels"]["io.elesim.demo.owner"] = "a"*32
    elif change == "entry":
        image["Config"]["Entrypoint"] = ["/bin/sh"]
    elif change == "layers":
        image["RootFS"]["Layers"].reverse()
    elif change == "base":
        images[pin["base_id"]]["Config"]["Labels"]["io.elesim.build_fingerprint"] = "b"*64
    with pytest.raises(ValueError, match="Docker"):
        demo.installed(**req)
    if change == "remote":
        assert all(call[1] == "context" for call in calls)


@pytest.mark.parametrize("change", ["proof_id", "engine_sha256", "owner", "network", "security",
                                    "sim_gpu", "peers_sha256", "package_id", "images"])
def test_receipts_must_describe_one_review_of_distinct_sites(stage, reviewed, tmp_path, change):
    inputs = _compare_inputs(reviewed, tmp_path)
    left = demo.installed(**stage(reviewed, "ui")[0])
    right = demo.installed(**stage(reviewed, "compute")[0])
    right[change] = {"proof_id":"a"*32, "engine_sha256":left["engine_sha256"], "owner":left["owner"],
                     "network":"lan", "security":"trusted-network", "sim_gpu":0, "peers_sha256":"b"*64,
                     "package_id":"c"*20, "images":left["images"]}[change]
    right.pop("receipt_sha256")
    right["receipt_sha256"] = demo._identity(right)
    inputs["ui"].write_text(json.dumps(left))
    inputs["compute"].write_text(json.dumps(right))
    with pytest.raises(ValueError):
        demo.compare(**inputs)


def test_candidate_15_installed_bundle_with_synthetic_engine(stage, request_plan, tmp_path):
    location = os.environ.get("ELESIM_DEMO_OFFLINE_SOURCE")
    if not location:
        pytest.skip("set ELESIM_DEMO_OFFLINE_SOURCE for standalone bundle inspection")
    source = Path(location).absolute()
    req = dict(request_plan, source=source, package=source / "dist/candidate-15", proof_id="c"*32)
    inputs = _compare_inputs(req, tmp_path)
    for host in ("ui", "compute"):
        receipt = demo.installed(**stage(req, host)[0])
        inputs[host].write_text(json.dumps(receipt))
    assert demo.compare(**inputs)["package_id"] == "149e535bf462136d33b1"
