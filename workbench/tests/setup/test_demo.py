"""Demo packaging and local lifecycle. Network and hardware use separate tests."""
from __future__ import annotations

from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import tarfile
import xml.etree.ElementTree as ET

import pytest
import yaml

from installer.demo import backup, native
from installer.demo.artifact import check_package, inventory
from installer.demo.cli import operate, parser
from installer.demo.containers import role_service
from installer.demo.engine import Engine, labels
from installer.demo.ownership import Installation, write_record
from installer.demo.site import ROLES, Site, render


ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT/"demo.example.yaml"


@pytest.fixture
def site():
    return Site.load(EXAMPLE)


def configured(tmp_path, **changes):
    path = tmp_path/"site.yaml"
    path.write_text(yaml.safe_dump(dict(yaml.safe_load(EXAMPLE.read_text()), **changes)))
    return path


def test_sim_only_never_seeds_or_starts_robot(tmp_path, site):
    isolated = site.simulation()
    assert isolated.graph("sim", "tailscale0").domain == 44
    assert isolated.graph("ui", "eth0").ports == "18410-18441"
    assert not site.sim_only
    for role in ("pilot", "ui", "sim"):
        graph = isolated.graph(role, "tailscale0")
        assert site.hosts["robot"] not in graph.peers
        run = tmp_path/role
        render(isolated, role, ROOT/"payload/config"/role, graph, run, run)
        cfg = yaml.safe_load((run/"runtime.yaml").read_text())
        assert cfg["dds"]["system_id"] == "elesim_demo_sim"
        if role == "sim":
            assert cfg["runtime"]["mirror_robot_id"] == ""
            app = yaml.safe_load((run/"config.yaml").read_text())
            assert app["robot"]["go2"]["locomotion"]["general"]["mirror_from_host"] is False
        elif role == "pilot":
            assert cfg["runtime"]["active_target"] == "sim-default"
        else:
            assert cfg["presentation"]["show_zed_preview"] is False
    with pytest.raises(ValueError):
        isolated.graph("robot", "tailscale0")
    with pytest.raises(ValueError):
        isolated.rehearsal()
    with pytest.raises(ValueError):
        site.rehearsal().simulation()
    with pytest.raises(SystemExit):
        parser().parse_args(["up", "sim", "--trial", "--sim-only"])
    with pytest.raises(ValueError):
        Site.load(configured(tmp_path, sim_only=True))


def test_site_keeps_endpoints_fixed_and_split_ips_valid(tmp_path, site):
    assert site.local_address(["pilot", "sim"]) == site.hosts["pilot"]
    with pytest.raises(ValueError):
        site.local_address(["pilot", "ui"])
    hosts = {r: f"192.168.23.{i+1}" for i, r in enumerate(ROLES)}
    lan = Site.load(configured(tmp_path, network="lan", hosts=hosts))
    for role in ROLES:
        graph = lan.graph(role, "eth2")
        assert graph.interface == "eth2" and graph.domain == 42
        assert set(graph.peers) == set(hosts.values())
        run = tmp_path/role
        render(lan, role, ROOT/"payload/config"/role, graph, run, run)
        cfg = yaml.safe_load((run/"runtime.yaml").read_text())
        assert cfg["dds"]["network_interface"] == "eth2"
        assert cfg["dds"]["discovery_mode"] == "static"
        assert cfg["dds"]["security_profile"] == "trusted-network"
        runtime = cfg["runtime"]
        assert runtime["endpoint_id"] in {"ui-main", "sim-default", "pilot-main", "robot-go2"}
        if role == "pilot":
            assert runtime["active_target"] == "robot-go2"
        elif role == "sim":
            assert runtime["mirror_robot_id"] == "robot-go2"
            app = yaml.safe_load((run/"config.yaml").read_text())
            assert app["mode"] == "remote"
            assert app["robot"]["go2"]["locomotion"]["general"]["mirror_from_host"]
        elif role == "robot":
            assert cfg["arm"]["baudrate"] == 57600
            assert cfg["go2"]["network_interface"] != "eth2"
            assert cfg["go2"]["ros_domain_id"] != 42
            assert cfg["go2"]["stand_on_start"] == "none"
            assert cfg["go2"]["gait_on_start"] == "none"
            assert cfg["go2"]["shutdown_mode"] == "stop"
            assert cfg["go2"]["stop_on_zero_vel"] is True
            assert cfg["camera"]["enabled"]
        else:
            assert cfg["presentation"]["show_zed_preview"]


@pytest.mark.parametrize("changes", [
    {"network": "lan"}, {"network": "unknown"}, {"hosts": {"ui":"100.64.1.1"}},
    {"scenario": "general"}, {"trial": True}, {"security": "no"}, {"sim_gpu": True},
    {"desktop_install": "../elsewhere"}, {"robot":{"device":"/etc/config"}},
    {"robot":{"unitree_interface":"tailscale0"}}, {"robot":{"baudrate":0}},
    {"robot":{"unitree_domain":42}}, {"robot":{"unitree_workspace":"/opt/../root"}},
    {"ssh_password":"not-supported"},
])
def test_bad_sites_fail_closed(tmp_path, changes):
    with pytest.raises(ValueError):
        Site.load(configured(tmp_path, **changes))


def test_duplicate_field_and_unsafe_unitree_interface_fail(tmp_path, site):
    file = configured(tmp_path)
    file.write_text(file.read_text()+"network: tailscale\n")
    with pytest.raises(ValueError, match="unique"):
        Site.load(file)
    with pytest.raises(ValueError, match="Unitree"):
        site.graph("robot", site.robot.unitree_interface)
    with pytest.raises(ValueError):
        site.rehearsal().graph("robot", "tailscale0")
    with pytest.raises(ValueError):
        replace(site, security="sros2").rehearsal()
    with pytest.raises(ValueError):
        site.graph("ui","eth0", desktop_lan=True)


def test_desktop_lan_split_and_trial(site, tmp_path):
    host = "192.168.23.13"
    lan = Site.load(configured(tmp_path, network="lan", hosts=dict.fromkeys(ROLES, host)))
    assert lan.local_address(ROLES) == host
    graph = lan.graph("sim", "eth0", desktop_lan=True)
    trial = lan.rehearsal().graph("ui","eth0",desktop_lan=True)
    assert graph.ports == "17910-17941" and trial.ports == "18160-18191"
    assert graph.peers == ("127.0.0.1",)
    xml = ET.fromstring(graph.xml())
    assert xml.find(".//NetworkInterface").attrib["name"] == "eth0"
    assert xml.findtext(".//ExternalNetworkAddress") == host
    assert xml.findtext(".//AllowMulticast") == "false"
    assert xml.findtext(".//MaxAutoParticipantIndex") == "15"
    sim = role_service("sim","image",replace(lan,sim_gpu=2),graph,"container:net",tmp_path)
    assert sim["pull_policy"] == "never" and sim["network_mode"] == "container:net"
    assert sim["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["2"]
    assert "CUDA_VISIBLE_DEVICES" not in sim["environment"]
    assert "DISPLAY" not in sim["environment"]
    pilot = role_service("pilot","image",lan,graph,"container:net",tmp_path)
    assert "deploy" not in pilot and pilot["environment"]["NVIDIA_VISIBLE_DEVICES"] == "void"


def test_secure_configuration_has_no_plaintext_fallback(tmp_path, site):
    site = replace(site, security="sros2")
    run = tmp_path/"run/pilot/generated"
    graph = site.graph("pilot","tailscale0")
    render(site, "pilot", ROOT/"payload/config/pilot", graph, run, "/demo")
    dds = yaml.safe_load((run/"runtime.yaml").read_text())["dds"]
    assert dds["security_profile"] == "sros2" and dds["enclave"] == "/elesim_demo/pilot"
    with pytest.raises(ValueError, match="keystore"):
        role_service("pilot","tag",site,graph,"host",run)
    store = tmp_path/"security/pilot"
    store.mkdir(parents=True)
    mounts = role_service("pilot","tag",site,graph,"host",run)["volumes"]
    assert mounts[-1]["source"] == str(store) and mounts[-1]["read_only"]


def test_installation_refuses_unknown_prefix_link_or_engine(tmp_path):
    with pytest.raises(ValueError):
        Installation(tmp_path, create=True)
    prefix = tmp_path/"fresh"
    inst = Installation(prefix, create=True)
    inst.pin_engine({"context":"default", "id":"A"}, create=True)
    with pytest.raises(ValueError):
        inst.pin_engine({"context":"default", "id":"B"}, create=True)
    (tmp_path/"link").symlink_to(prefix)
    with pytest.raises(ValueError):
        Installation(tmp_path/"link")
    with pytest.raises(ValueError):
        inst.path("../bad")
    (prefix/"current").symlink_to("/tmp/unowned")
    with pytest.raises(ValueError):
        inst.current()


def _installed(tmp_path, *, role="robot"):
    inst = Installation(tmp_path/"original", create=True)
    bundle = tmp_path/"bundle"
    src = bundle/"roles"/role
    src.mkdir(parents=True)
    (src/"fixture.txt").write_text("robot wheel model policy")
    (bundle/"demo").write_text("#!/usr/bin/python3\n")
    write_record(bundle/"manifest.json", dict(format=1, revision="b"*40, dirty=False, files=inventory(bundle)))
    key = check_package(bundle)
    root = inst.path(key)
    root.mkdir(parents=True)
    build = native.native_id(src)
    bundle.rename(root/"bundle")
    state = dict(owner=inst.owner, release=key, roles=[role], images={})
    if role == "robot":
        dest = inst.root/"native"/build
        for name in ("venv/lib", "native", "ros/install"):
            folder = dest/name
            folder.mkdir(parents=True)
            (folder/"installed").write_text(name)
        (dest/"venv/lib64").symlink_to("lib")
        write_record(dest/"built.json", dict(owner=inst.owner, build=build))
        state.update(native=build, native_digest=native.fingerprint(dest))
    write_record(root/"installed.json", state)
    inst.activate(key)
    return inst, state


def test_offline_robot_recovery_without_credentials_or_rebuild(tmp_path, monkeypatch):
    inst, state = _installed(tmp_path)
    (inst.root/"security").mkdir()
    (inst.root/"security/private").touch()
    folder = tmp_path/"archive"
    signature = backup.freeze(inst, state, folder, EXAMPLE)
    assert len(signature) == 64
    assert not any(p.is_symlink() or p.name=="private" for p in folder.rglob("*"))
    assert folder.stat().st_mode & 0o077 == 0
    assert (folder/"site.yaml").stat().st_mode & 0o077 == 0
    assert backup.verify(folder, signature)["native"] == state["native"]
    target = Installation(tmp_path/"fresh", create=True)
    monkeypatch.setattr(native.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(native, "_authorize_bridge", lambda *_: None)
    checks = []
    monkeypatch.setattr(native, "preflight", checks.append)
    monkeypatch.setattr(native, "_run", lambda *_a,**_k: pytest.fail("unexpected process"))
    sources = backup.sources([(folder,signature)], ["robot"])
    assert backup.restore(target, sources) == state["release"]
    assert checks == [target.root/"native"/state["native"]]
    assert target.current()["owner"] != inst.owner
    native.verify(target, target.current())
    assert (target.root/"site.yaml").read_bytes() == EXAMPLE.read_bytes()
    with pytest.raises(ValueError):
        backup.restore(target, sources)
    (checks[0]/"native/installed").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        native.verify(target, target.current())


@pytest.mark.parametrize("fault", ["link","extra","missing","changed","bad-digest"])
def test_recovery_verifies_before_import(tmp_path, fault):
    inst, state = _installed(tmp_path)
    archive = tmp_path/"private"
    signature = backup.freeze(inst, state, archive, EXAMPLE)
    if fault == "link":
        (archive/"unrecognized").symlink_to("/tmp")
    if fault == "extra":
        (archive/"extra").touch()
    if fault == "missing":
        (archive/"site.yaml").unlink()
    if fault == "changed":
        (archive/"robot/native/installed").write_text("changed")
    if fault == "bad-digest":
        signature = "a"*64
    with pytest.raises(ValueError):
        backup.verify(archive, signature)


def test_clean_commit_cannot_relabel_an_old_wheel(tmp_path):
    from zipfile import ZipFile
    from installer.demo.artifact import verify_wheel
    root = tmp_path/"elesim_sim"
    root.mkdir()
    code = root/"demo.py"
    code.write_text("version = 1")
    data = root/"demo_d100.f32"
    data.write_bytes(b"commands")
    wheel = tmp_path/"release.whl"
    with ZipFile(wheel, "w") as archive:
        for path in (code, data):
            archive.write(path, path.relative_to(tmp_path))
    verify_wheel(tmp_path, root.name, wheel)
    code.write_text("version = 2")
    with pytest.raises(ValueError, match="differ"):
        verify_wheel(tmp_path, root.name, wheel)
    code.write_text("version = 1")
    data.unlink()
    with pytest.raises(ValueError, match="differ"):
        verify_wheel(tmp_path, root.name, wheel)


def test_installation_refuses_changed_artifact(tmp_path):
    inst, state = _installed(tmp_path)
    (inst.path(state["release"])/"bundle/demo").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        inst.current()


@pytest.mark.parametrize("fault", ["tag","ref","path","repositories",None])
def test_saved_images_must_be_untagged_and_regular(tmp_path, fault):
    file = tmp_path/"ui.tar"
    with tarfile.open(file, "w") as archive:
        def write(name, data):
            raw = json.dumps(data).encode()
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            archive.addfile(member, BytesIO(raw))
        write("manifest.json", [dict(Config="config", Layers=["layer"], RepoTags=["other:x"] if fault=="tag" else None)])
        write("config", dict(rootfs=dict(diff_ids=["test"]), config=dict(Labels={"a":"b"})))
        write("index.json", dict(manifests=[dict(annotations={"io.containerd.image.name":"other:x"}
              if fault=="ref" else {})]))
        if fault == "path":
            write("../outside", {})
        if fault == "repositories":
            write("repositories", {"other":"x"})
    if fault is None:
        assert backup._image_metadata(file)["layers"] == ["test"]
    else:
        with pytest.raises(ValueError):
            backup._image_metadata(file)


def test_restored_image_requires_immutable_id_and_known_origin(tmp_path):
    inst = Installation(tmp_path/"target", create=True)
    src = Installation(tmp_path/"source", create=True)
    key = "a"*20
    engine = Engine.__new__(Engine)
    engine.installation = inst
    engine.inspect = lambda *args: {"Id": "this", "Config": {"Labels": labels(src, "ui", key)}}
    pin = dict(ref="local", id="this", origin=src.owner)
    engine.verified_image("ui",key,pin)
    for change in ({"id":"another"},{"origin":inst.owner}):
        with pytest.raises(ValueError):
            engine.verified_image("ui",key,{**pin,**change})


def test_local_home_measurement_only_reaches_robot_and_never_persists(tmp_path, site):
    from installer.demo.robot import Robot
    flag = "--measure-home-once"
    inst, state = _installed(tmp_path)
    robot = Robot(inst, state)
    assert flag not in robot.start_command(robot.unit, "config")
    assert flag not in robot.start_command(robot.bridge, "config", measure_home_once=True)
    assert flag in robot.start_command(robot.unit, "config", measure_home_once=True)
    assert flag not in robot.start_command(robot.unit, "config")
    assert not parser().parse_args(["up", "robot"]).measure_home_once
    with pytest.raises(SystemExit):
        parser().parse_args(["up", "robot", flag, "--trial"])
    args = parser().parse_args(["up", "ui", flag])
    with pytest.raises(ValueError, match="Robot alone"):
        operate(inst, dict(state, roles=["ui"]), args, site)


def test_trial_cannot_start_native_robot(tmp_path, site):
    inst, state = _installed(tmp_path)
    args = parser().parse_args(["up","robot","--trial"])
    with pytest.raises(ValueError, match="Never start"):
        operate(inst, state, args, site)
