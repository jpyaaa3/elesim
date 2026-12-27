from __future__ import annotations

import http.client
import json
import re
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from elesim_connections.connection_gui import (
    ConnectionJob,
    ConnectionManagerApplication,
    ConnectionManagerServer,
    connection_manager_web_root,
    setup_web_font_root,
)
from elesim_connections.connection_manager import (
    ConnectionTopology,
    DdsEndpoint,
    DdsGraphSettings,
    ManagedHost,
    RoleAssignment,
    SshEndpoint,
)
from elesim_connections.connections import _BuildLogForwarder
from elesim_connections.secure_deployment import RuntimeLaunchOptions
from elesim_setup.ownership import SystemdUnitOwnership, write_ownership_manifest


FINGERPRINT = "SHA256:" + "A" * 43


def test_installation_lookup_rejects_unmounted_local_path(tmp_path):
    app = _application(tmp_path)
    with pytest.raises(ValueError, match="installed paths"):
        app.installation_choices({"local": True, "install_root": "/other", "bin_dir": "/other/bin", "ssh": None})


def test_local_native_installation_lookup_skips_docker_releases(tmp_path):
    root = tmp_path / "robot"
    bin_dir = root / "bin"
    root.mkdir()
    bin_dir.mkdir()
    install_uuid = "64c395aa-c19f-4555-8594-6f9291219eb7"
    write_ownership_manifest(
        prefix=root,
        bin_dir=bin_dir,
        edition="general",
        inventory_roots=(),
        managed_roots=(),
        created_roots=(root, bin_dir),
        wrapper_paths=(),
        systemd_units=(
            SystemdUnitOwnership(
                name="elesim-robot.service",
                destination="/etc/systemd/system/elesim-robot.service",
                sha256="a" * 64,
            ),
            SystemdUnitOwnership(
                name="elesim-unitree-bridge.service",
                destination="/etc/systemd/system/elesim-unitree-bridge.service",
                sha256="b" * 64,
            ),
        ),
        install_uuid=install_uuid,
    )
    app = ConnectionManagerApplication(
        state_path=tmp_path / "connections.json",
        token="test-session-token",
        runner=lambda *_: None,
        local_install_root=root,
        local_bin_dir=bin_dir,
    )

    assert app.installation_choices({
        "local": True,
        "install_root": str(root),
        "bin_dir": str(bin_dir),
        "ssh": None,
    }) == {
        "installations": [{
            "name": f"Robot ({root})",
            "install_uuid": install_uuid,
            "install_mode": "native",
            "project": "",
            "releases": [],
        }]
    }


@pytest.mark.parametrize("has_release", [False, True])
@pytest.mark.parametrize("install_name", ["quiet_otter", ""])
def test_installation_lookup_remote_uses_pinned_endpoint(
    tmp_path, monkeypatch, has_release, install_name
):
    from types import SimpleNamespace
    from elesim_connections import secure_deployment
    install_uuid = "64c395aa-c19f-4555-8594-6f9291219eb7"
    project = "elesim-quiet_otter"
    commands = []
    from elesim_setup.releases import ReleaseManifest, release_key
    release = ReleaseManifest(
        install_uuid=install_uuid, source_revision="git-" + "a" * 40,
        platform="linux/amd64", role_images={"sim": "elesim/sim:quiet_otter-calm_eagle"},
        image_ids={"sim": "sha256:" + "b" * 64},
        build_fingerprints={"sim": "c" * 64}, runtime_data_digest="d" * 64,
    ).validate()

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def run(self, command):
            commands.append(command)
            if command[-1] == "identity":
                result = {
                    "schema_version": 1,
                    "install_uuid": install_uuid,
                    "project": project,
                }
                if install_name:
                    result["install_name"] = install_name
            else:
                result = ([{**release.to_dict(), "release_key": release_key(release)}] if has_release else [])
            return SimpleNamespace(stdout=json.dumps(result))

    class Connector:
        def __init__(self, **kwargs):
            pass

        def connect(self, endpoint):
            assert endpoint.pinned_fingerprint == FINGERPRINT
            return Session()

    monkeypatch.setattr(secure_deployment, "ParamikoConnector", Connector)
    result = _application(tmp_path).installation_choices({
        "local": False, "install_root": "/opt/elesim", "bin_dir": "/opt/elesim/bin",
        "ssh": _ssh("server", 2222).to_dict(),
    })
    choices = [{
        "key": release_key(release),
        "label": "1. sim: calm_eagle",
        "role_labels": {"sim": "sim: calm_eagle"},
        "roles": ["sim"],
    }] if has_release else []
    assert result["installations"] == [{
        "name": install_name or project,
        "install_uuid": install_uuid,
        "project": project,
        "releases": choices,
    }]
    assert commands == [("/opt/elesim/bin/elesim-net", "identity"), ("/opt/elesim/bin/elesim-net", "releases")]


@pytest.mark.parametrize(
    "changes, expected_error",
    [
        pytest.param({}, None, id="native"),
        pytest.param({"install_uuid": "bad"}, "UUID", id="malformed-uuid"),
        pytest.param({"prefix": "/other"}, "paths do not match ownership", id="wrong-prefix"),
        pytest.param({"bin_dir": "/other/bin"}, "paths do not match ownership", id="wrong-bin"),
        pytest.param({"schema_version": True}, "identity schema", id="boolean-schema"),
    ],
)
def test_native_installation_lookup_skips_docker_releases(tmp_path, monkeypatch, changes, expected_error):
    from types import SimpleNamespace
    from elesim_connections import secure_deployment

    identity = {
        "schema_version": 1, "install_mode": "native",
        "install_uuid": "64c395aa-c19f-4555-8594-6f9291219eb7",
        "prefix": "/opt/elesim", "bin_dir": "/opt/elesim/bin",
    }
    identity.update(changes)
    commands = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def run(self, command):
            commands.append(command)
            assert command == ("/opt/elesim/bin/elesim-net", "identity")
            return SimpleNamespace(stdout=json.dumps(identity))

    class Connector:
        def __init__(self, **kwargs):
            pass

        def connect(self, endpoint):
            assert endpoint.pinned_fingerprint == FINGERPRINT
            return Session()

    monkeypatch.setattr(secure_deployment, "ParamikoConnector", Connector)
    app = _application(tmp_path)
    query = {"local": False, "install_root": "/opt/elesim", "bin_dir": "/opt/elesim/bin",
             "ssh": _ssh("jetson", 22).to_dict()}
    if expected_error:
        with pytest.raises(ValueError, match=expected_error):
            app.installation_choices(query)
    else:
        result = app.installation_choices(query)["installations"][0]
        assert result["install_uuid"] == identity["install_uuid"]
        assert result["install_mode"] == "native"
        assert result["project"] == ""
        assert result["releases"] == []
    assert len(commands) == 1


def _ssh(host: str, port: int) -> SshEndpoint:
    return SshEndpoint(
        host=host,
        port=port,
        user="elesim",
        identity_file="~/.ssh/elesim_ed25519",
        pinned_fingerprint=FINGERPRINT,
    )


def _topology() -> ConnectionTopology:
    return ConnectionTopology(
        system_id="lab_arm",
        security_profile="sros2",
        dds_graph=DdsGraphSettings(domain_id=18, discovery_mode="static"),
        hosts=(
            ManagedHost(
                host_id="laptop",
                local=True,
                dds=DdsEndpoint("100.64.0.10", "tailscale0"),
                ssh=None,
                assignments=(
                    RoleAssignment("pilot", "pilot-main"),
                    RoleAssignment("ui", "ui-main"),
                ),
            ),
            ManagedHost(
                host_id="compute",
                local=False,
                dds=DdsEndpoint("100.64.0.20", "tailscale0"),
                ssh=_ssh("compute.example", 2222),
                assignments=(RoleAssignment("sim", "sim-main"),),
            ),
            ManagedHost(
                host_id="robot",
                local=False,
                dds=DdsEndpoint("100.64.0.30", "tailscale0"),
                ssh=_ssh("robot.example", 2201),
                assignments=(RoleAssignment("robot", "robot-main"),),
                install_mode="native",
                jetson=True,
                install_root="/opt/elesim-robot",
                bin_dir="/usr/local/bin",
                lifecycle="systemd",
            ),
        ),
    ).validate()


def _partial_topology() -> ConnectionTopology:
    return ConnectionTopology(
        system_id="lab_sim",
        security_profile="trusted-network",
        hosts=(
            ManagedHost(
                host_id="laptop",
                local=True,
                dds=DdsEndpoint("100.64.0.40", "tailscale0"),
                ssh=None,
                assignments=(
                    RoleAssignment("pilot", "pilot-main"),
                    RoleAssignment("sim", "sim-main"),
                    RoleAssignment("ui", "ui-main"),
                ),
            ),
        ),
    ).validate()


def _preflight_payload() -> dict[str, object]:
    return {
        "schema_version": 2,
        "discovery_mode": "static",
        "hosts": [
            {
                "id": "laptop",
                "local": True,
                "dds": {"address": "100.64.0.10", "interface": "tailscale0"},
                "ssh": None,
            },
            {
                "id": "compute",
                "local": False,
                "dds": {"address": "100.64.0.20", "interface": "tailscale0"},
                "ssh": {
                    "host": "compute-management.example",
                    "port": 22,
                    "user": "elesim",
                },
            },
        ],
        "probe_ssh": True,
    }


def _application(
    tmp_path: Path,
    *,
    runner=lambda _topology, _action, _log: None,
    probe=None,
    tailscale_probe=None,
    gpu_mode: str = "inherit",
    gpu_device: str = "",
) -> ConnectionManagerApplication:
    return ConnectionManagerApplication(
        state_path=tmp_path / "connections.json",
        token="test-session-token",
        runner=runner,
        fingerprint_probe=probe,
        tailscale_fingerprint_probe=tailscale_probe,
        gpu_mode=gpu_mode,
        gpu_device=gpu_device or ("GPU-test" if gpu_mode == "specific" else ""),
    )


def test_editor_saves_under_gui_selected_system(tmp_path):
    root = tmp_path / "connections"
    app = ConnectionManagerApplication(
        state_path=tmp_path / "draft.json", workspace_root=root,
        token="test", runner=lambda *_: None,
    )
    assert app.load_topology(required=False) is None
    first = _topology()
    app.save_topology(first.to_dict())
    assert app.state_path == root / first.system_id / "topology.json"
    second = replace(first, system_id="second")
    app.save_topology(second.to_dict())
    assert ConnectionTopology.load(root / first.system_id / "topology.json") == first
    assert app.load_topology() == second
    assert not (tmp_path / "draft.json").exists()


def test_unbound_editor_resumes_latest_saved_system(tmp_path):
    root = tmp_path / "connections"
    first = _topology()
    writer = ConnectionManagerApplication(
        state_path=tmp_path / "editor-first.json",
        workspace_root=root,
        token="test",
        runner=lambda *_: None,
    )
    writer.save_topology(first.to_dict())

    # A fresh unbound invocation gets a new editor state path.  It must still
    # restore the system-scoped file saved by the previous invocation.
    reopened = ConnectionManagerApplication(
        state_path=tmp_path / "editor-second.json",
        workspace_root=root,
        token="test",
        runner=lambda *_: None,
    )
    assert reopened.load_topology(required=False) == first
    assert reopened.state_path == root / first.system_id / "topology.json"


def test_editor_refuses_symlink_workspace(tmp_path):
    root = tmp_path / "connections"
    root.mkdir()
    (root / "lab_arm").symlink_to(tmp_path, target_is_directory=True)
    app = ConnectionManagerApplication(
        state_path=tmp_path / "draft.json", workspace_root=root,
        token="test", runner=lambda *_: None,
    )
    with pytest.raises(ValueError, match="symlink"):
        app.save_topology(_topology().to_dict())


def _wait_for_job(app: ConnectionManagerApplication) -> dict[str, object]:
    deadline = time.monotonic() + 2
    while True:
        snapshot = app.job_snapshot()
        if snapshot["status"] not in {"running", "cancelling"}:
            return snapshot
        assert time.monotonic() < deadline, snapshot
        time.sleep(0.01)


def test_job_keeps_tailscale_login_url_in_browser_interaction_only(
    tmp_path: Path,
) -> None:
    release = threading.Event()

    def runner(topology: ConnectionTopology, _action: str, log):
        forwarder = _BuildLogForwarder(
            topology.host("compute"), log, phase="network"
        )
        forwarder("stderr", "https://login.tail")
        forwarder("stderr", "scale.com/a/abc_123\n")
        release.wait(timeout=2)
        return topology

    app = _application(tmp_path, runner=runner)
    app.save_topology(_topology().to_dict())
    app.start_job("prepare")
    deadline = time.monotonic() + 2
    while app.job_snapshot()["interaction"] is None:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    running = app.job_snapshot()
    assert running["interaction"] == {
        "kind": "tailscale-login",
        "url": "https://login.tailscale.com/a/abc_123",
        "host": "network compute [stderr]",
    }
    assert not any("login.tailscale.com" in line for line in running["logs"])
    release.set()
    assert _wait_for_job(app)["status"] == "completed"


def test_successful_job_persists_sidecar_discovered_topology(tmp_path: Path) -> None:
    original = _topology()
    updated_host = replace(
        original.host("compute"),
        dds=replace(
            original.host("compute").dds,
            address="100.100.100.42",
            address_source="tailscale",
        ),
    )
    updated = replace(
        original,
        hosts=tuple(
            updated_host if host.host_id == "compute" else host
            for host in original.hosts
        ),
    ).validate()
    app = _application(
        tmp_path,
        runner=lambda _topology, _action, _log: updated,
    )
    app.save_topology(original.to_dict())

    app.start_job("prepare")
    finished = _wait_for_job(app)

    assert finished["status"] == "completed"
    assert finished["topology_updated"] is True
    assert app.load_topology().host("compute").dds.address == "100.100.100.42"


def test_job_does_not_resave_a_runner_persisted_topology_after_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _topology()
    updated_host = replace(
        original.host("compute"),
        dds=replace(original.host("compute").dds, address="100.100.100.43"),
    )
    updated = replace(
        original,
        hosts=tuple(
            updated_host if host.host_id == "compute" else host
            for host in original.hosts
        ),
    ).validate()
    original_save = ConnectionTopology.save
    app = _application(tmp_path)
    app.save_topology(original.to_dict())

    def runner(_topology, _action, _log):
        original_save(updated, app.state_path)
        return updated

    app.runner = runner

    def unexpected_save(_topology, _path):
        raise AssertionError("pre-persisted topology must not be saved after commit")

    monkeypatch.setattr(ConnectionTopology, "save", unexpected_save)
    app.start_job("prepare")
    finished = _wait_for_job(app)

    assert finished["status"] == "completed"
    assert finished["topology_updated"] is True
    assert ConnectionTopology.load(app.state_path) == updated


def test_failed_job_reports_a_runner_persisted_topology_update(tmp_path: Path) -> None:
    original = _topology()
    updated_host = replace(
        original.host("compute"),
        dds=replace(original.host("compute").dds, address="100.100.100.44"),
    )
    updated = replace(
        original,
        hosts=tuple(
            updated_host if host.host_id == "compute" else host
            for host in original.hosts
        ),
    ).validate()
    app = _application(tmp_path)
    app.save_topology(original.to_dict())

    def runner(_topology, _action, _log):
        updated.save(app.state_path)
        raise RuntimeError("run prepare before start")

    app.runner = runner
    app.start_job("start")
    finished = _wait_for_job(app)

    assert finished["status"] == "failed"
    assert finished["topology_updated"] is True
    assert ConnectionTopology.load(app.state_path) == updated


@pytest.mark.parametrize(
    "mode, payload, expected",
    [
        pytest.param(
            "inherit",
            {"gpu_inherit": True, "gpu_device": "2", "viewer": True},
            RuntimeLaunchOptions(True, "2", True),
            id="legacy-shared",
        ),
        pytest.param(
            "cpu",
            {
                "pilot_gpu_inherit": False, "pilot_gpu_device": "",
                "sim_gpu_inherit": True, "sim_gpu_device": "GPU-fixed-123",
                "viewer": False,
            },
            RuntimeLaunchOptions(
                False, "", False, pilot_gpu_inherit=False,
                sim_gpu_inherit=True, sim_gpu_device="GPU-fixed-123",
            ),
            id="independent-pilot-sim",
        ),
    ],
)
def test_start_job_forwards_ephemeral_runtime_launch_options(tmp_path, mode, payload, expected):
    class Runner:
        def __init__(self) -> None:
            self.options: list[RuntimeLaunchOptions | None] = []

        def set_runtime_launch_options(
            self, options: RuntimeLaunchOptions | None
        ) -> None:
            self.options.append(options)

        def __call__(self, topology, _action, _log):
            return topology

    runner = Runner()
    app = _application(tmp_path, runner=runner, gpu_mode=mode)
    app.save_topology(_topology().to_dict())
    before = app.state_path.read_bytes()
    app.start_job("start", payload.copy())
    finished = _wait_for_job(app)
    assert finished["status"] == "completed"
    assert finished["runtime_options"] == payload
    assert runner.options == [expected]
    assert app.state_path.read_bytes() == before


@pytest.fixture(scope="module")
def manager_assets():
    root = connection_manager_web_root()
    catalog = json.loads((root / "i18n.json").read_text(encoding="utf-8"))
    html = (root / "index.html").read_text(encoding="utf-8")
    script = (root / "app.js").read_text(encoding="utf-8")
    style = (root / "style.css").read_text(encoding="utf-8")

    return root, catalog, html, script, style


def test_connection_gui_assets_have_bilingual_drag_drop_board(manager_assets):
    root, catalog, html, script, style = manager_assets
    assert set(catalog) == {"ko", "en"}
    assert set(catalog["ko"]) == set(catalog["en"])
    assert all(
        (root / name).is_file()
        for name in (
            "index.html",
            "style.css",
            "app.js",
            "icon.svg",
            "pencil.svg",
            "private-key-warning.svg",
        )
    )
    assert '<title data-i18n="app.title">EleSim Connection Manager</title>' in html
    assert '<img src="/icon.svg" alt="">' in html
    assert '<link rel="icon" href="/icon.svg" type="image/svg+xml">' in html
    assert "background: rgb(200 200 100);" in style
    assert (setup_web_font_root() / "NotoSansCJKkr-Regular.otf").is_file()
    assert 'url("/fonts/NotoSansCJKkr-Regular.otf")' in (
        root / "style.css"
    ).read_text(encoding="utf-8")
    assert html.count("data-banner-close") == 2
    assert "banner.querySelector(\".banner-message\")" in script
    assert "setTimeout(() => { banner.hidden = true;" not in script
    assert 'id="host-grid"' in html
    assert 'id="host-template"' in html
    assert 'id="add-host"' in html
    assert 'class="icon-button add-role"' in html
    assert 'class="host-name"' in html
    assert 'data-field="host-id"' not in html
    assert 'class="icon-button rename-host"' in html
    assert '<img src="/pencil.svg" alt="">' in html
    assert 'class="icon-button move-host-up"' in html
    assert 'class="icon-button move-host-down"' in html
    assert "function beginHostRename(slot)" in script
    assert "function moveHost(slot, offset)" in script
    assert 'const hostId = card(slot).querySelector(".host-name").value.trim().toLowerCase();' in script
    assert ".host-name" in style
    assert "text-transform: uppercase" not in style
    assert catalog["ko"]["action.add.host"] == "컴퓨터 추가"
    assert catalog["en"]["action.add.host"] == "Add a computer"
    assert catalog["ko"]["ssh.key.notRequired"] == "필요 없음"
    assert catalog["en"]["ssh.key.notRequired"] == "Not required"
    assert catalog["ko"]["install.lookup.blocked"] == "먼저 SSH 호스트키 확인을 완료하십시오"
    assert catalog["en"]["install.lookup.blocked"] == "Verify the SSH host key first"
    assert 'class="lookup-installation" data-i18n="install.lookup"' in html
    assert "button.lookup-installation:disabled" in style
    assert 'button.dataset.i18n = ready ? "install.lookup" : "install.lookup.blocked";' in script
    assert "if (!installationLookupReady(slot)) return;" in script
    assert 'data-field="unused"' not in html
    assert ".drop-zone { position: relative; display: grid; min-height: 320px; grid-template-columns: repeat(2, minmax(0, 1fr))" in style
    assert ".robot-host .unit-lanes { grid-template-columns: minmax(0, 1.08fr) minmax(0, .92fr); gap: 7px; }" in style
    assert "grid-auto-rows: minmax(124px, auto)" in style
    assert "padding: 8px 8px 34px" in style
    assert ".robot-host .runtime-lane .drop-zone { grid-template-columns: 1fr; }" in style
    assert ".robot-lane .drop-zone { border-color: #b2a5ca; grid-template-columns: 1fr; }" in style
    assert ".drop-zone.empty::before" in style
    assert ".drop-guidance" in style
    assert 'guidance.textContent = t("role.add.guidance")' in script
    assert 'if (zone.dataset.dropUnit === "runtime")' in script
    assert ".ssh-column { display: flex; flex-direction: column; background: #fafbfc; }" in style
    assert ".ssh-fields { display: flex; min-height: 304px; flex: 1; flex-direction: column; }" in style
    assert ".local-security-warning { display: grid; min-height: 309px;" in style
    assert ".network-fields { min-height: 304px; }" in style
    assert '<div class="column-heading"><h3 data-i18n="column.network"></h3></div>' in html
    assert ".install-fields { margin-top: 9px; padding-top: 0; }" in style
    assert ".install-fields { margin-top: 10px;" not in style
    assert catalog["ko"]["host.local"] == "이 기기에서 연결 관리자가 실행 중임"
    assert catalog["en"]["host.local"] == "Connection manager is now running on this device"
    assert ".robot-host .local-choice { display: none; }" in style
    assert "local.checked = !robot && (operational || computerSlots.length === 1);" in script
    assert catalog["ko"]["ssh.title"] == "SSH 검증"
    assert "color: var(--ink); font-size: var(--font-body); font-weight: 700" in style
    assert "letter-spacing: normal; text-transform: none" in style
    assert 'class="column-heading"><h3 data-i18n="ssh.title"></h3><label class="local-choice"' in html
    assert 'data-i18n="ssh.local"' not in html
    assert 'data-field="ssh-user" type="text"' in html
    disabled_rules = [
        declarations for selectors, declarations in re.findall(r"([^{}]+)\{([^{}]*)\}", style)
        if 'input[data-field="ssh-port"]:disabled' in {
            selector.strip() for selector in selectors.split(",")
        }
    ]
    assert any(
        all(value in declarations for value in (
            "background: #f2f4f3", "color: #4f5c56", "opacity: 1",
        )) for declarations in disabled_rules
    )
    assert '<img src="/private-key-warning.svg" alt="">' in html
    assert 'class="private-key-local" data-i18n="ssh.private.local"' in html
    assert catalog["ko"]["ssh.private.local"] == "이 기기에서 개인키를 생성합니다."
    assert catalog["en"]["ssh.private.local"] == "The private key is generated on this device."
    assert 'data-i18n="ssh.private.warning"' in html
    assert catalog["ko"]["ssh.private.warning"] == "개인키는 외부에 노출하지 마십시오!"
    assert "width: min(190px, 78%)" in style
    assert 'data-field="install-release"' not in html
    assert 'releaseSelect.className = "role-release"' in script
    assert 'release_key' in script
    assert catalog["ko"]["role.release"] == "별칭"
    assert catalog["en"]["role.release"] == "Call sign"
    assert catalog["en"]["role.add.guidance"] == "Use the [+] button above to add a role card."
    assert 'warning.hidden = !isActive(slot) || local !== slot;' in script
    assert "nextRoleNumbers = {pilot: 1, ui: 1, sim: 1, robot: 1}" in script
    assert "appendRoleCard(role, target)" in script
    assert "const first = createHost({operational: true});" in script
    assert "const second = createHost();" not in script
    assert "const robot = createHost({robot: true});" not in script
    assert (
        ".banner.notice { border: 1px solid #9fc4eb; "
        "background: var(--accent-soft); color: var(--accent-dark); }"
        in style
    )


def test_connection_gui_workflow(manager_assets):
    _, catalog, html, script, style = manager_assets
    assert 'id="topology-mode"' not in html
    assert html.index('id="system-id"') < html.index('id="security"')
    assert html.index('id="domain-id"') < html.index('id="security"')
    assert "topologyMode" not in script
    assert 'id="discovery"' not in html
    assert "ensureRoutedDiscovery" not in script
    assert "notice.tailscale.static" not in script
    assert 'discovery_mode: "static"' in script
    assert 'id="apply"' in html
    assert 'id="restart"' not in html
    assert 'class="workflow-actions"' in html
    assert 'id="workflow-stage"' not in html
    assert 'data-i18n="advanced.title"' not in html
    assert 'id="host-check"' not in html
    assert 'id="rotate"' not in html
    assert 'id="runtime-stop"' in html
    assert 'id="runtime-stop" type="button" class="danger-button" data-i18n="action.stop" disabled' not in html
    assert 'id="recover"' not in html
    assert 'id="runtime-restart"' not in html
    assert 'class="workflow-layout"' in html
    assert 'data-step="login"' not in html
    assert 'id="tailscale-login"' not in html
    assert html.index('data-step="save"') < html.index('data-step="apply"')
    assert html.index('data-step="apply"') < html.index('data-step="start"')
    assert "grid-template-columns: repeat(3" in style
    assert 'data-state="pending"' in html
    assert 'id="cancel"' not in html
    assert 'data-i18n="actions.title"' in html
    assert 'id="pilot-gpu-inherit"' in html
    assert 'id="pilot-gpu-device"' in html
    assert 'id="sim-gpu-inherit"' in html
    assert 'id="sim-gpu-device"' in html
    assert 'id="headless" type="checkbox" checked' in html
    assert 'class="boot-options"' in html
    assert 'data-i18n="actions.help"' not in html
    assert 'maintenance-actions' not in html
    assert 'workflow.save.help' not in html
    assert 'workflow.apply.help' not in html
    assert 'workflow.start.help' not in html
    assert 'workflow.stage.unsaved' not in script
    assert 'derived-heading' not in html
    assert 'derived-peers' not in html
    assert 'renderDerivedPeers' not in script
    assert not any(key.startswith("derived.") for key in catalog["ko"])
    assert 'function runApplyJob()' in script
    assert 'apply.textContent = t("action.prepare")' in script
    assert '"runtime-start": !busy && !initializerComplete && workflowSaved && workflowApplied' in script
    assert "runtimeRestartable" not in script
    assert 'let workflowRequiresFreshSave = true;' in script
    assert 'if (topologyAppliedByThisJob && !workflowRequiresFreshSave)' in script
    assert 'workflowRequiresFreshSave = false;' in script
    assert 'error.workflow.incomplete' in script
    assert 'host.state || "unknown"' in script
    assert 'workflow.login.title' not in script and 'workflow.login.title' not in html
    assert 'if (action === "network") return "login";' not in script
    assert 'await startJob("network");' not in script
    assert 'sidecarLoginRequired' not in script
    assert 'byId("tailscale-login").addEventListener' not in script
    assert '["prepare", "provision", "deploy", "rotate"].includes(job.action)' in script
    assert 'byId("runtime-start").addEventListener("click", () => startJob("start").catch(showError))' in script
    assert 'byId("runtime-stop").addEventListener("click", () => requestRuntimeStop().catch(showError))' in script
    assert 'api("/api/job/stop"' in script
    assert 'byId("runtime-stop").disabled' not in script
    assert 'byId("restart").addEventListener' not in script


def test_connection_gui_boot_controls(manager_assets):
    _, catalog, html, script, style = manager_assets
    assert "function runtimeLaunchOptions()" in script
    assert '`${role}_gpu_inherit`' in script
    assert '`${role}_gpu_device`' in script
    assert 'viewer: byId("headless")?.checked === false' in script
    assert "const workflowReady = workflowSaved && workflowApplied;" in script
    assert "const optionsLocked = runtimeOptionsLocked || !workflowReady || !runtimeReady;" in script
    assert 'bootOptions.classList.toggle("runtime-options-locked", optionsLocked);' in script
    assert "let runtimeOptionsLocked = false;" in script
    assert "let gpuInheritAvailable = null;" in script
    assert "let jobSubmissionPending = false;" in script
    assert "let workflowStarted = false;" in script
    assert "const initializerComplete = workflowStarted;" in script
    assert "if (jobSubmissionPending) return;" in script
    assert "jobSubmissionPending = true;" in script
    assert "updateWorkflow(true);" in script
    assert "jobSubmissionPending = false;" in script
    assert "workflowStarted = job.status === \"completed\";" in script
    assert "function setRuntimeOptionsLocked(locked)" in script
    assert "restoreRuntimeOptions(job);" in script
    assert 'if (job.status === "cancelled") {' in script
    cancelled = script.split('if (job.status === "cancelled") {', 1)[1].split("\n    }", 1)[0]
    assert "runtimeOptionsLocked = false;" in cancelled
    assert "markWorkflowDirty();" in cancelled
    assert 'if (job.status === "cancelled") byId("save").focus();' in script
    assert 'job.action !== "start"' in script
    assert "if (locksRuntimeOptions) setRuntimeOptionsLocked(true);" in script
    assert "if (!running && runtimeOptionsLocked) setRuntimeOptionsLocked(false);" not in script
    assert "JSON.stringify(payload)" in script
    assert 'control.closest(".boot-options")' in script
    assert "function applyRuntimeCapabilities(context)" in script
    assert "context?.runtime_options?.gpu_inherit_available === true" in script
    assert "policy.mode === \"specific\"" in script
    assert 'policy?.mode === "cpu"' in script
    assert "inherit.disabled = optionsLocked || fixed || !available" in script
    assert "device.disabled = optionsLocked || fixed || !available || !inherit.checked" in script
    assert ".boot-options" in style
    assert "min-height: 150px" in style
    assert '.workflow-step[data-step="start"] { min-height: 192px; }' in style
    assert "grid-column: 3; grid-row: 1" in style
    assert "display: grid" in style
    assert "--boot-device-width: 96px" in style
    assert "grid-template-rows: minmax(0, 1fr) auto" in style
    assert ".workflow-step > button, .workflow-actions { align-self: end; }" in style
    assert "justify-items: end" in style
    assert "padding-left: 0" in style
    assert "justify-content: end" in style
    assert "grid-template-columns: max-content 12px minmax(0, var(--boot-device-width)) 17px" in style
    assert html.index('data-i18n="boot.pilot.gpu.inherit"') < html.index('id="pilot-gpu-device"')
    assert html.index('id="pilot-gpu-device"') < html.index('id="pilot-gpu-inherit"')
    assert html.index('data-i18n="boot.sim.gpu.inherit"') < html.index('id="sim-gpu-device"')
    assert html.index('id="sim-gpu-device"') < html.index('id="sim-gpu-inherit"')
    assert html.index('data-i18n="boot.headless"') < html.index('id="headless"')
    assert ".boot-viewer-option" in style and "min-height: 30px" in style
    assert ".workflow-actions { display: grid; grid-column: 1 / -1" in style
    assert '.boot-gpu-option select:disabled' in style
    assert ".boot-options.runtime-options-locked { opacity: .42; }" in style
    assert ".workflow-steps" in style and "align-items: stretch" in style
    assert ".stop-step button" in style and "height: 100%" in style
    assert '.workflow-step[data-enabled="false"] button' in style
    assert 'startJob("check")' not in script
    assert 'workflow.stage.' not in script


def test_connection_gui_drag_and_drop(manager_assets):
    _, catalog, html, script, style = manager_assets
    assert 'data-drop-slot="com4"' not in html
    assert 'data-slot="robot"' not in html
    assert 'data-drop-unit="runtime"' in html
    assert 'data-drop-unit="robot"' in html
    assert "dragstart" in script and "dataTransfer" in script
    assert "let roleCards = [];" in script
    assert "function insertRoleInOrder" in script
    assert "roleCards.splice(insertionIndex, 0, moving);" in script
    assert "function dropPlacement(zone, pointerX, pointerY, draggedCardId = \"\")" in script
    assert "pointerX >= rect.left" in script
    assert "pointerX <= rect.right" in script
    assert "pointerY >= rect.top" in script
    assert "pointerY <= rect.bottom" in script
    assert "function dropChangesOrder" not in script
    assert "const previewPlacement = allowed ? placement : null;" in script
    assert "function updateDropPreview(zone, placement, draggedCardId)" in script
    assert 'dropPlaceholder.className = "role-block drop-placeholder"' in script
    assert "zone.insertBefore(dropPlaceholder, target);" in script
    assert ".role-block.drop-placeholder" in style
    assert "visibility: hidden" in style
    assert "dashed #6d9dcc" not in style
    assert ".role-block.drag-source-hidden { position: fixed; visibility: hidden; pointer-events: none; }" in style
    assert "previous.left - current.left" in script
    assert '{duration: 150, easing: "ease-out"}' in script
    assert "function updateDragAutoScroll(pointerY)" in script
    assert "window.scrollBy(0, dragScrollSpeed);" in script
    assert "window.requestAnimationFrame(runDragAutoScroll)" in script
    assert "targetCardId," in script
    assert 'return `${role}-${number}`;' in script
    assert "firstEndpointIds" not in script
    assert catalog["ko"]["actions.title"] == "연결 확인"
    assert catalog["en"]["actions.title"] == "Check Connections"


def test_connection_gui_ssh_and_installation_fields(manager_assets):
    _, catalog, html, script, style = manager_assets
    ssh_key_fields = re.findall(
        r'<input\b[^>]*data-field="ssh-key"[^>]*>',
        html,
    )
    assert len(ssh_key_fields) == 1
    assert all("value=" not in field for field in ssh_key_fields)
    ssh_tailscale_fields = re.findall(
        r'<input\b[^>]*data-field="ssh-tailscale"[^>]*>',
        html,
    )
    assert len(ssh_tailscale_fields) == 1
    assert "ssh-tailscale" in script
    assert "ssh.help" not in catalog["ko"]
    assert catalog["en"]["ssh.title"] == "Validation via SSH"
    ssh_host_fields = re.findall(
        r'<input\b[^>]*data-field="ssh-host"[^>]*>',
        html,
    )
    assert len(ssh_host_fields) == 1
    assert all("readonly" not in value and "disabled" not in value for value in ssh_host_fields)
    assert 'class="host-column ssh-column"' in html
    assert 'id="add-host-dialog"' in html
    assert 'name="new-host-kind" value="robot"' in html
    assert "function createHost(" in script
    assert "function bindHostCardEvents(" in script
    assert "function updateRoleChoices(" in script
    assert "coturn-fields" not in html
    assert "updateCoturnVisibility" not in script
    assert "updateCoturnSecurity" not in script
    assert "host.coturn" not in script
    assert 'data-field="robot-install-root"' in html
    assert 'data-field="robot-bin-dir"' in html
    assert 'data-field="robot-install-uuid"' in html
    assert 'data-field="robot-install-name"' in html
    assert "robot-install-fields" in html
    assert "const robotInstallationCatalogs = {};" in script
    assert "function installationOptionLabel(item)" in script
    assert catalog["ko"]["install.native"] == "네이티브 Robot"
    assert catalog["en"]["install.native"] == "Native Robot"
    assert 'lookupInstallation(slot, "robot")' in script
    assert 'install_mode === "native"' in script
    assert 'host.ssh.host' in script
    assert "let schemaVersion = 5;" in script
    assert "function sshEndpointFromForm(slot)" in script
    assert "error.ssh.host.required" in script
    assert "function releaseOptionLabel(release, role)" in script
    assert "role_labels" in script
    assert 'const host = field(slot, "ssh-host").value.trim();' in script
    assert "syncSshAddress" not in script
    assert 'container_network_mode === "tailscale-sidecar"' in script
    assert "const topologyAppliedByThisJob =" in script
    assert "if (!topologyAppliedByThisJob)" in script
    assert 'data-field="dds-address"' in html
    assert 'placeholder="100.x.y.z"' in html
    assert catalog["ko"]["action.cancel"] == "중단"
    assert catalog["ko"]["action.stop"] == "전체 종료"
    assert catalog["ko"]["action.prepare"] == "실행 준비"
    assert catalog["ko"]["boot.gpu.free"] == "Free"
    assert catalog["en"]["action.prepare"] == "Prepare runtime"
    assert catalog["en"]["action.stop"] == "Stop all"
    assert catalog["en"]["boot.gpu.free"] == "Free"


def test_application_validates_and_atomically_saves_mode_0600(tmp_path: Path) -> None:
    app = _application(tmp_path)
    topology = _topology()

    validated = app.validate_topology(topology.to_dict())
    saved = app.save_topology(topology.to_dict())
    context = app.context()

    assert validated["valid"] is True and validated["saved"] is False
    assert saved["saved"] is True and saved["mode"] == "0600"
    assert saved["saved_path"] == str(app.state_path)
    assert app.state_path.stat().st_mode & 0o777 == 0o600
    assert context["topology"] == topology.to_dict()
    assert context["manager_transport"]["containerized"] is False
    assert context["manager_transport"]["tailscale_proxy"] is False
    assert context["manager_transport"]["container_network_mode"] == "direct-host"
    assert context["runtime_options"] == {
        "gpu_inherit_available": True,
        "gpu_policies": {"pilot": {"mode": "inherit", "device": ""}, "ui": {"mode": "inherit", "device": ""}},
    }
    assert context["derived_static_peers"]["compute"] == [
        "100.64.0.20",
        "100.64.0.10",
        "100.64.0.30",
    ]
    encoded = json.dumps(context)
    assert "BEGIN PRIVATE KEY" not in encoded
    assert "test-session-token" not in encoded

    unsafe = topology.to_dict()
    unsafe["hosts"][1]["ssh"]["private_key"] = "-----BEGIN PRIVATE KEY-----"
    with pytest.raises(ValueError, match="secret material"):
        app.save_topology(unsafe)


@pytest.mark.parametrize("gpu_mode", ("cpu", "specific"))
def test_non_inherit_install_disables_and_rejects_gpu_override(
    tmp_path: Path, gpu_mode: str
) -> None:
    class Runner:
        def set_runtime_launch_options(self, _options) -> None:
            pass

        def __call__(self, topology, _action, _log):
            return topology

    app = _application(tmp_path, runner=Runner(), gpu_mode=gpu_mode)
    app.save_topology(_topology().to_dict())

    assert app.context()["runtime_options"] == {
        "gpu_inherit_available": False,
        "gpu_policies": {"pilot": {"mode": gpu_mode, "device": "GPU-test" if gpu_mode == "specific" else ""}, "ui": {"mode": "inherit", "device": ""}},
    }
    with pytest.raises(ValueError, match="inherit-mode installation"):
        app.start_job(
            "start",
            {"gpu_inherit": True, "gpu_device": "0", "viewer": False},
        )

    app.start_job(
        "start",
        {"gpu_inherit": False, "gpu_device": "", "viewer": False},
    )
    assert _wait_for_job(app)["status"] == "completed"


def test_context_exposes_the_selected_container_network_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ELESIM_CONTAINER_NETWORK_MODE", "tailscale-sidecar")

    context = _application(tmp_path).context()

    assert (
        context["manager_transport"]["container_network_mode"]
        == "tailscale-sidecar"
    )


def test_context_restores_managed_generation_without_private_material(
    tmp_path: Path,
) -> None:
    authority = tmp_path / "authority" / "lab_arm"
    authority.mkdir(parents=True)
    (authority / "active.json").write_text(
        json.dumps({"generation": "g-20260807t000000000000z-abcdef123456"}),
        encoding="utf-8",
    )
    app = ConnectionManagerApplication(
        state_path=tmp_path / "connections.json",
        token="test-session-token",
        runner=lambda _topology, _action, _log: None,
        authority_root=tmp_path / "authority",
    )
    app.save_topology(_topology().to_dict())

    security = app.context()["security"]
    assert security == {
        "profile": "sros2",
        "managed_generation": "g-20260807t000000000000z-abcdef123456",
    }
    assert "BEGIN PRIVATE KEY" not in json.dumps(security)


def test_application_rejects_symlinked_authority_root(tmp_path: Path) -> None:
    real_root = tmp_path / "real-authority"
    real_root.mkdir()
    linked_root = tmp_path / "linked-authority"
    linked_root.symlink_to(real_root, target_is_directory=True)

    with pytest.raises(ValueError, match="authority root.*symlink"):
        ConnectionManagerApplication(
            state_path=tmp_path / "connections.json",
            token="test-session-token",
            runner=lambda _topology, _action, _log: None,
            authority_root=linked_root,
        )


def test_application_saves_partial_topology_without_robot(tmp_path: Path) -> None:
    app = _application(tmp_path)
    topology = _partial_topology()

    response = app.save_topology(topology.to_dict())

    assert response["valid"] is True
    saved = ConnectionTopology.load(tmp_path / "connections.json")
    assert "topology_mode" not in saved.to_dict()
    assert {assignment.role for host in saved.hosts for assignment in host.assignments} == {
        "pilot",
        "sim",
        "ui",
    }


def test_application_rejects_topology_from_another_system_workspace(
    tmp_path: Path,
) -> None:
    app = ConnectionManagerApplication(
        state_path=tmp_path / "connections" / "alpha" / "topology.json",
        token="test-session-token",
        runner=lambda _topology, _action, _log: None,
        expected_system_id="alpha",
    )
    with pytest.raises(ValueError, match="does not match this workspace"):
        app.save_topology(_topology().to_dict())


def test_application_load_rejects_swapped_system_topology(
    tmp_path: Path,
) -> None:
    path = tmp_path / "connections" / "alpha" / "topology.json"
    path.parent.mkdir(parents=True)
    _topology().save(path)
    app = ConnectionManagerApplication(
        state_path=path,
        token="test-session-token",
        runner=lambda _topology, _action, _log: None,
        expected_system_id="alpha",
    )
    with pytest.raises(ValueError, match="does not match this workspace"):
        app.load_topology()


def test_fingerprint_probe_uses_explicit_non_default_ssh_port(tmp_path: Path) -> None:
    calls: list[tuple[str, int]] = []

    def probe(host: str, port: int) -> str:
        calls.append((host, port))
        return FINGERPRINT

    app = _application(tmp_path, probe=probe)
    result = app.probe_fingerprint({"host": "compute.example", "port": 2222})

    assert calls == [("compute.example", 2222)]
    assert result == {"fingerprint": FINGERPRINT}
    with pytest.raises(ValueError, match="exactly host and port"):
        app.probe_fingerprint(
            {"host": "compute.example", "port": 2222, "password": "forbidden"}
        )

    invalid = _application(tmp_path, probe=lambda _host, _port: "SHA256:not-valid")
    with pytest.raises(RuntimeError, match="invalid host key"):
        invalid.probe_fingerprint({"host": "compute.example", "port": 2222})


def test_tailscale_probe_uses_keyless_probe_and_port_22(tmp_path: Path) -> None:
    calls: list[tuple[str, int]] = []

    def probe(host: str, port: int) -> str:
        calls.append((host, port))
        return FINGERPRINT

    app = _application(
        tmp_path,
        probe=lambda _host, _port: pytest.fail("ordinary SSH probe must not run"),
        tailscale_probe=probe,
    )

    assert app.probe_fingerprint(
        {"host": "100.74.222.24", "port": 22, "auth_mode": "tailscale"}
    ) == {"fingerprint": FINGERPRINT}
    assert calls == [("100.74.222.24", 22)]
    with pytest.raises(ValueError, match="port 22"):
        app.probe_fingerprint(
            {"host": "100.74.222.24", "port": 2222, "auth_mode": "tailscale"}
        )


def test_two_host_preflight_is_ephemeral_and_can_probe_ssh(tmp_path: Path) -> None:
    calls: list[tuple[str, int]] = []

    def probe(host: str, port: int) -> str:
        calls.append((host, port))
        return FINGERPRINT

    app = _application(tmp_path, probe=probe)
    result = app.validate_preflight(_preflight_payload())

    assert result["valid"] is True
    assert result["derived_static_peers"] == {
        "laptop": ["100.64.0.20"],
        "compute": ["100.64.0.10"],
    }
    assert result["ssh_checks"]["compute"]["host"] == "compute-management.example"
    assert calls == [("compute-management.example", 22)]
    assert result["ssh_checks"]["compute"]["checked"] is True
    assert result["ssh_checks"]["compute"]["fingerprint"] == FINGERPRINT
    assert not (tmp_path / "connections.json").exists()


def test_two_host_preflight_rejects_secrets_and_http_port(tmp_path: Path) -> None:
    app = _application(tmp_path)
    unsafe = _preflight_payload()
    unsafe["token"] = "secret"
    with pytest.raises(ValueError, match="secret material"):
        app.validate_preflight(unsafe)

    invalid = _preflight_payload()
    invalid["hosts"][0]["dds"]["address"] = "100.64.0.10:8080"
    with pytest.raises(ValueError, match="port"):
        app.validate_preflight(invalid)


def test_background_deploy_is_bounded_and_redacts_sensitive_logs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[tuple[ConnectionTopology, str]] = []

    def runner(topology: ConnectionTopology, action: str, log) -> None:
        calls.append((topology, action))
        log("staging compute")
        log("password=must-not-reach-browser")

    app = _application(tmp_path, runner=runner)
    app.save_topology(_topology().to_dict())

    started = app.start_job("deploy")
    finished = _wait_for_job(app)

    assert started["action"] == "deploy"
    assert calls == [(_topology(), "deploy")]
    assert finished["status"] == "completed"
    assert finished["logs"] == [
        "staging compute",
        "password=[redacted]",
    ]
    assert "must-not-reach-browser" not in json.dumps(finished)
    terminal = capsys.readouterr().out
    assert "[connection-manager] staging compute" in terminal
    assert "[connection-manager] password=[redacted]" in terminal
    assert "must-not-reach-browser" not in terminal


def test_background_prepare_is_a_first_class_job_action(tmp_path: Path) -> None:
    calls: list[str] = []

    def runner(_topology: ConnectionTopology, action: str, log) -> None:
        calls.append(action)
        log("security prepared")

    app = _application(tmp_path, runner=runner)
    app.save_topology(_topology().to_dict())

    started = app.start_job("prepare")
    finished = _wait_for_job(app)

    assert started["action"] == "prepare"
    assert calls == ["prepare"]
    assert finished["status"] == "completed"


def test_runtime_stop_runs_when_no_other_job_is_active(tmp_path: Path) -> None:
    calls: list[str] = []

    def runner(_topology: ConnectionTopology, action: str, _log) -> None:
        calls.append(action)

    app = _application(tmp_path, runner=runner)
    app.save_topology(_topology().to_dict())

    started = app.start_job("stop")
    finished = _wait_for_job(app)

    assert started["action"] == "stop"
    assert calls == ["stop"]
    assert finished["status"] == "completed"
    assert finished["action"] == "stop"


def test_runtime_stop_waits_for_active_job_rollback_then_runs(tmp_path: Path) -> None:
    prepare_entered = threading.Event()
    release_prepare = threading.Event()
    calls: list[str] = []

    def runner(_topology: ConnectionTopology, action: str, log) -> None:
        calls.append(action)
        if action == "prepare":
            log("prepare started")
            prepare_entered.set()
            release_prepare.wait(timeout=2)
            log("prepare continued")
        else:
            log("runtime stopped")

    app = _application(tmp_path, runner=runner)
    app.save_topology(_topology().to_dict())
    app.start_job("prepare")
    assert prepare_entered.wait(timeout=1)

    requested = app.start_job("stop")
    duplicate = app.start_job("stop")
    assert requested["status"] == "cancelling"
    assert requested["action"] == "stop"
    assert duplicate["status"] == "cancelling"

    release_prepare.set()
    finished = _wait_for_job(app)

    assert calls == ["prepare", "stop"]
    assert finished["status"] == "completed"
    assert finished["action"] == "stop"
    assert "runtime stopped" in finished["logs"]
    assert "prepare continued" not in finished["logs"]


def test_security_generation_actions_require_sros2(tmp_path: Path) -> None:
    app = _application(tmp_path)
    raw = _topology().to_dict()
    raw["security_profile"] = "trusted-network"
    app.save_topology(raw)

    with pytest.raises(ValueError, match="requires the sros2"):
        app.start_job("provision")
    with pytest.raises(ValueError, match="requires the sros2"):
        app.start_job("rotate")


def test_background_job_cancels_at_the_next_log_boundary(tmp_path: Path) -> None:
    entered = threading.Event()
    continue_runner = threading.Event()

    def runner(_topology: ConnectionTopology, _action: str, log) -> None:
        log("staged")
        entered.set()
        continue_runner.wait(timeout=2)
        log("switch")

    app = _application(tmp_path, runner=runner)
    app.save_topology(_topology().to_dict())
    app.start_job("rotate")
    assert entered.wait(timeout=1)

    with pytest.raises(RuntimeError, match="cannot be changed during deployment"):
        app.save_topology(_topology().to_dict())
    with pytest.raises(RuntimeError, match="rollback"):
        app.request_shutdown()

    snapshot = app.cancel_job()
    continue_runner.set()
    finished = _wait_for_job(app)

    assert snapshot["status"] == "cancelling"
    assert finished["status"] == "cancelled"
    assert finished["logs"] == ["staged"]


def test_cancel_after_runner_commit_is_reported_as_completed(tmp_path: Path) -> None:
    committed = threading.Event()
    finish_runner = threading.Event()

    def runner(_topology: ConnectionTopology, _action: str, log) -> None:
        log("commit-authority")
        committed.set()
        finish_runner.wait(timeout=2)

    app = _application(tmp_path, runner=runner)
    app.save_topology(_topology().to_dict())
    app.start_job("rotate")
    assert committed.wait(timeout=1)

    snapshot = app.cancel_job()
    finish_runner.set()
    finished = _wait_for_job(app)

    assert snapshot["status"] == "cancelling"
    assert finished["status"] == "completed"
    assert finished["logs"] == ["commit-authority"]


def test_server_rejects_non_loopback_bind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="loopback"):
        ConnectionManagerServer(("0.0.0.0", 0), _application(tmp_path))


def test_http_boundary_requires_token_and_sets_strict_headers(tmp_path: Path) -> None:
    app = _application(tmp_path)
    app.save_topology(_topology().to_dict())
    server = ConnectionManagerServer(("127.0.0.1", 0), app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        connection = http.client.HTTPConnection(host, port, timeout=2)
        connection.request("GET", "/api/context")
        response = connection.getresponse()
        assert response.status == 401
        assert response.getheader("Cache-Control") == "no-store"
        assert response.getheader("Content-Security-Policy") == "default-src 'none'"
        response.read()
        connection.close()

        connection = http.client.HTTPConnection(host, port, timeout=2)
        connection.request(
            "GET",
            "/api/context",
            headers={"X-Elesim-Token": "test-session-token"},
        )
        response = connection.getresponse()
        payload = json.loads(response.read())
        assert response.status == 200
        assert payload["topology_exists"] is True
        assert "test-session-token" not in json.dumps(payload)
        connection.close()

        preflight = _preflight_payload()
        preflight["probe_ssh"] = False
        connection = http.client.HTTPConnection(host, port, timeout=2)
        connection.request(
            "POST",
            "/api/preflight",
            body=json.dumps(preflight),
            headers={
                "X-Elesim-Token": "test-session-token",
                "Content-Type": "application/json",
            },
        )
        response = connection.getresponse()
        payload = json.loads(response.read())
        assert response.status == 200
        assert payload["valid"] is True
        assert payload["ssh_checks"]["compute"]["checked"] is False
        connection.close()

        connection = http.client.HTTPConnection(host, port, timeout=2)
        connection.request("GET", "/app.js")
        response = connection.getresponse()
        assert response.status == 200
        assert "script-src 'self'" in response.getheader("Content-Security-Policy")
        assert response.getheader("Cache-Control") == "no-store"
        response.read()
        connection.close()

        connection = http.client.HTTPConnection(host, port, timeout=2)
        connection.request("GET", "/private-key-warning.svg")
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Type") == "image/svg+xml"
        assert len(response.read()) > 1_000
        connection.close()

        connection = http.client.HTTPConnection(host, port, timeout=2)
        connection.request("GET", "/pencil.svg")
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Type") == "image/svg+xml"
        pencil = response.read()
        assert pencil.startswith(b"<svg ")
        assert len(pencil) > 500
        connection.close()

        connection = http.client.HTTPConnection(host, port, timeout=2)
        connection.request("GET", "/fonts/NotoSansCJKkr-Regular.otf")
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Type") == "font/otf"
        assert "font-src 'self'" in response.getheader("Content-Security-Policy")
        assert len(response.read()) > 1_000_000
        connection.close()

        connection = http.client.HTTPConnection(host, port, timeout=2)
        connection.request("GET", "/connection_gui.py")
        response = connection.getresponse()
        assert response.status == 404
        assert response.getheader("Cache-Control") == "no-store"
        response.read()
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_http_boundary_rejects_bodies_over_one_mibibyte(tmp_path: Path) -> None:
    app = _application(tmp_path)
    server = ConnectionManagerServer(("127.0.0.1", 0), app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        connection = http.client.HTTPConnection(host, port, timeout=2)
        connection.putrequest("POST", "/api/validate")
        connection.putheader("X-Elesim-Token", "test-session-token")
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", str(1_048_577))
        connection.endheaders()
        response = connection.getresponse()
        payload = json.loads(response.read())
        assert response.status == 400
        assert "too large" in payload["error"]
        assert response.getheader("Cache-Control") == "no-store"
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_job_log_cursor_handles_idle_tail_truncation_and_replacement(monkeypatch):
    from elesim_connections import connection_gui
    monkeypatch.setattr(connection_gui, "_MAX_JOB_LOGS", 2)
    job = ConnectionJob(logs=["first"])
    first = job.snapshot()
    assert first["logs"] == ["first"] and first["log_reset"]
    cursor = first["log_cursor"]
    idle = job.snapshot(cursor)
    assert idle["logs"] == [] and not idle["log_reset"]
    job.append_log("second")
    job.append_log("third")
    delta = job.snapshot(cursor)
    assert delta["logs"] == ["second", "third"] and not delta["log_reset"]
    job.append_log("fourth")
    stale = job.snapshot(cursor)
    assert stale["logs"] == ["third", "fourth"] and stale["log_reset"]
    job.error = "stop"
    assert job.snapshot(stale["log_cursor"])["error"] == "stop"
    replacement = ConnectionJob(logs=["new"]).snapshot(stale["log_cursor"])
    assert replacement["log_reset"] and replacement["logs"] == ["new"]


def _version_app(tmp_path):
    app = ConnectionManagerApplication(
        state_path=tmp_path / "connections" / "lab_arm" / "topology.json",
        token="test", expected_system_id="lab_arm", local_install_root=tmp_path,
        local_bin_dir=tmp_path / "bin", runner=lambda *_: pytest.fail("wrong deployment path"),
    )
    app.save_topology(_topology().to_dict())
    return app


@pytest.mark.parametrize("action,options,expected", [
    ("track", {"branch": "feature/new-ik"}, ("--branch", "feature/new-ik")),
    ("track", {"branch": "demo", "exclude": True}, ("--branch", "demo", "--exclude-from-all")),
    ("freeze", {}, ()), ("recover-update", {}, ()), ("discard-update", {}, ()),
])
def test_versions_job_calls_the_operator_cli_without_resaving(tmp_path, monkeypatch, action, options, expected):
    from elesim_connections.secure_deployment import _LocalSession

    app = _version_app(tmp_path)
    calls = []
    original = app.state_path.stat().st_mtime_ns

    def run(self, argv, *, output):
        calls.append(argv)
        output("stdout", "release ready\n")

    monkeypatch.setattr(_LocalSession, "run_streaming", run)
    app.start_job(action, {"system_id": "lab_arm", **options})
    job = _wait_for_job(app)
    assert calls == [(str(tmp_path / "bin/elesim"), action, "lab_arm", *expected)]
    assert job["status"] == "completed" and job["logs"] == ["release ready"]
    assert job["topology_updated"] is not bool(options.get("plan"))
    assert original == app.state_path.stat().st_mtime_ns


@pytest.mark.parametrize("action", ["update", "overwrite", "rollback"])
def test_version_apply_uses_the_displayed_plan_once(tmp_path, monkeypatch, action):
    from elesim_connections.secure_deployment import _LocalSession, RemoteCommandResult

    app = _version_app(tmp_path)
    arguments = dict(system_id="lab_arm", **({"sha": "AB"} if action == "overwrite" else {}))
    command = (str(tmp_path / "bin/elesim"), action, "lab_arm")
    if action == "overwrite":
        command += ("ab",)
    calls = []

    def run(self, argv, *, output):
        calls.append((argv, self._timeout_s))
        output("stderr", "preparing remote\n")
        stdout = json.dumps(dict(status="plan", system="lab_arm", action=action, branch="feature/ik",
                                 review="1"*64, sha="ab"*20, blocked=[], running=["jetson/robot"],
                                 changes=["jetson/robot"], units={"private": "unpublished"}))
        if argv[-1] == "--plan":
            output("stdout", stdout)
        return RemoteCommandResult(0, stdout=stdout)

    monkeypatch.setattr(_LocalSession, "run_streaming", run)
    original = app.state_path.stat().st_mtime_ns
    apply = dict(arguments, plan=False, review="1"*64)
    with pytest.raises(ValueError, match="preview"):
        app.start_job(action, apply)
    app.start_job(action, dict(arguments, plan=True))
    job = _wait_for_job(app)
    assert job["status"] == "completed" and not job["topology_updated"]
    assert "unpublished" not in json.dumps(job)
    assert job["version_plan"]["review"] == apply["review"]
    assert job["version_plan"]["running"] == ["jetson/robot"]
    assert job["logs"] == ["preparing remote"]
    with pytest.raises(ValueError, match="preview"):
        app.start_job(action, dict(apply, review="2"*64))
    if action == "overwrite":
        with pytest.raises(ValueError, match="preview"):
            app.start_job(action, dict(apply, sha="c"))
    app.start_job(action, apply)
    applied = _wait_for_job(app)
    assert applied["status"] == "completed" and applied["topology_updated"]
    assert not applied["version_plan"] and applied["elapsed_s"] >= 0
    assert calls == [((*command, "--plan"), 1800), ((*command, "--review", "1"*64), 12 * 3600)]
    with pytest.raises(ValueError, match="preview"):
        app.start_job(action, apply)
    assert original == app.state_path.stat().st_mtime_ns


@pytest.mark.parametrize("blocked,rewritten", [(["sim"], False), ([], True)])
def test_blocked_plan_cannot_be_approved(tmp_path, blocked, rewritten):
    app = _version_app(tmp_path)
    command = ("elesim", "update", "lab_arm", "--plan")
    payload = dict(status="plan", system="lab_arm", action="update", sha="a"*40, blocked=blocked,
                   running=[], changes=[], non_fast_forward=rewritten, review="0"*64)
    assert app._public_plan(command, json.dumps(payload))["review"] is None
    with pytest.raises(ValueError):
        app._public_plan(command, json.dumps(dict(payload, system="other")))


@pytest.mark.parametrize("kind,ref", [("branch", "feature/ik"), ("commit", "f")])
def test_create_new_instance_only_from_saved_template(tmp_path, kind, ref):
    app = _version_app(tmp_path)
    options = dict(system_id="lab_arm", new_system="my_experiment", kind=kind, ref=ref, without_robot=True)
    assert app._version_command(_topology(), "create", options) == (
        str(tmp_path / "bin/elesim"), "create", "my_experiment", "--from", "lab_arm", "--"+kind,
        ref, "--without-robot",
    )
    for invalid in ({"system_id": "other"}, {"new_system": "lab_arm"}, {"new_system": "../exit"},
                    {"without_robot": False}, {"kind": "file"}, {"ref": "--replace"}):
        with pytest.raises(ValueError):
            app.start_job("create", {**options, **invalid})


@pytest.mark.parametrize("action, options", [
    ("track", {"branch": "--installation"}), ("overwrite", {"sha": "zz", "plan": True}),
    ("update", {"plan": False}), ("overwrite", {"sha": "a", "plan": False}), ("rollback", {}),
    ("remove", {"all_hosts": True}), ("recover-update", {"job": "another"}),
    ("update", {"plan": True, "review": "a"*64}),
    ("update", {"system_id": "foreign", "plan": False}),
    ("update", {"plan": "false"}), ("update", {"plan": True, "argv": ["anything"]}),
    ("overwrite", {"sha": "f", "plan": True, "path": "/etc"}),
])
def test_version_job_rejects_arbitrary_fields_and_unsaved_system(tmp_path, action, options):
    app = _version_app(tmp_path)
    with pytest.raises(ValueError):
        app.start_job(action, {"system_id": "lab_arm", **options})
    assert app.job_snapshot()["status"] == "idle"


def test_explicit_host_versions_accepts_only_saved_units_and_public_fields(tmp_path, monkeypatch):
    from elesim_connections.secure_deployment import _LocalSession, RemoteCommandResult

    app = _version_app(tmp_path)
    topology = app.load_topology()
    row = dict(state="stopped", running_roles=[], registered="git-" + "a"*40,
               running=None, detail="private-data")
    hosts = {f"{h.host_id}/{u.unit_id}": row for h in topology.hosts for u in h.units}
    assert hosts
    def run(self, argv):
        assert argv == (str(tmp_path / "bin/elesim"), "versions", "lab_arm", "--hosts")
        return RemoteCommandResult(0, stdout=json.dumps(
            dict(system="lab_arm", hosts=dict(hosts, unexpected="private-data"))))
    monkeypatch.setattr(_LocalSession, "run", run)
    response = app.host_versions()
    assert response["hosts"].keys() == hosts.keys() and "private-data" not in json.dumps(response)
    row["running_roles"] = ["foreign"]
    with pytest.raises(ValueError, match="roles"):
        app.host_versions()


def test_versions_reports_public_fields_and_supports_untracked_systems(tmp_path, monkeypatch):
    from elesim_connections.secure_deployment import _LocalSession, RemoteCommandResult

    app = _version_app(tmp_path)
    response = dict(system="lab_arm", branch=None, enabled=False, selected=None, previous=None, pending=None)

    def run(self, argv):
        assert argv == (str(tmp_path / "bin/elesim"), "versions", "lab_arm")
        return RemoteCommandResult(0, stdout=json.dumps(response))

    monkeypatch.setattr(_LocalSession, "run", run)
    assert app.versions() == dict(system_id="lab_arm", branch="", enabled=False, selected=None,
                                  previous=None, pending=None, recovery_required=False, frozen=False,
                                  rollback_available=False, running=None, last_success=None, last_error=None,
                                  removal_pending=False)
    response.update(branch="demo", enabled=True, selected={"sha": "1"*40, "internal": "private"},
                    previous={"sha": None}, pending={"sha": "2"*40}, transaction="private",
                    recovery_required=True, running="3"*40, last_error="secret=abc",
                    last_success="2026-12-24T01:00:00Z", frozen=True)
    assert app.versions() == dict(system_id="lab_arm", branch="demo", enabled=True, selected="1"*40,
                                  previous=None, pending="2"*40, recovery_required=True,
                                  frozen=True, rollback_available=False, running="3"*40,
                                  last_success="2026-12-24T01:00:00Z", last_error="secret=[redacted]",
                                  removal_pending=False)
