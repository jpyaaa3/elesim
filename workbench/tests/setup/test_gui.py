from __future__ import annotations

import json
import http.client
import threading
import time
from types import SimpleNamespace
from pathlib import Path

import pytest

from elesim_setup.capabilities import HostCapabilities
from elesim_setup.gui import WizardApplication, WizardServer, web_root


@pytest.mark.parametrize("status,roles,developer,closed,expected", [
    ("completed", ("sim",), False, True, True),
    ("completed", ("sim",), True, True, True),
    ("completed", ("pilot", "robot"), True, True, True),
    ("completed", ("robot",), False, True, False),
    ("failed", ("sim",), True, True, False),
    ("cancelled", ("sim",), True, True, False),
    ("completed", ("sim",), True, False, False),
])
def test_quit_hands_successful_container_install_to_host(
    tmp_path, monkeypatch, status, roles, developer, closed, expected,
):
    from elesim_setup import gui
    handoff = tmp_path / "handoff"
    handoff.touch()
    monkeypatch.setenv("ELESIM_GUI_RELEASE_HANDOFF", str(handoff))
    custom_bin = tmp_path / "custom bin"

    class Server:
        def __init__(self, address, application):
            self.server_address = address
            self.application = application

        def serve_forever(self, **kwargs):
            app = self.application
            if status == "completed":
                app._run_install(SimpleNamespace(
                    roles=roles,
                    bin_dir=custom_bin,
                    developer_attachment=SimpleNamespace(enabled=developer),
                ))
            else:
                app.job.status = status
            app.close_requested = closed

        def server_close(self):
            pass

    monkeypatch.setattr(gui, "WizardServer", Server)
    assert gui.run_gui(source_root=tmp_path, invocation_dir=tmp_path,
                       repository="owner/repo", ref="main", capabilities=_capabilities(),
                       runner=lambda request, log: None) == 0
    expected_commands = ""
    if expected:
        expected_commands = str(custom_bin / "elesim-release") + "\n"
        if developer:
            expected_commands += str(custom_bin / "elesim-dev") + "\n"
    assert handoff.read_text() == expected_commands


def _capabilities() -> HostCapabilities:
    return HostCapabilities(
        architecture="x86_64",
        os_id="ubuntu",
        os_version="22.04",
        jetson=False,
        robot_installable=False,
        developer_installable=True,
        display_available=True,
        ssh_agent=False,
        gpu_devices=(),
        wslg_available=True,
    )


def test_gui_assets_and_korean_english_catalog_are_packaged() -> None:
    root = web_root()
    catalog = json.loads((root / "i18n.json").read_text(encoding="utf-8"))
    html = (root / "index.html").read_text(encoding="utf-8")
    script = (root / "app.js").read_text(encoding="utf-8")
    style = (root / "style.css").read_text(encoding="utf-8")

    assert (root / "index.html").is_file()
    assert (root / "app.js").is_file()
    assert (root / "style.css").is_file()
    assert (root / "icon.svg").is_file()
    assert (root / "fonts/NotoSansCJKkr-Regular.otf").is_file()
    assert set(catalog) == {"ko", "en"}
    assert set(catalog["ko"]) == set(catalog["en"])
    assert catalog["ko"]["roles.developer_attachment"] == "개발자 addon 추가"
    assert catalog["en"]["roles.developer_attachment"] == "Add developer addon"
    for section in ("roles", "paths", "compute", "review", "install"):
        assert catalog["ko"][f"step.{section}"] == catalog["ko"][f"{section}.title"]
        assert catalog["en"][f"step.{section}"] == catalog["en"][f"{section}.title"]
    assert catalog["en"]["roles.developer_attachment.help"] == (
        "Add a development container with the source, SDKs, and test tools."
    )
    assert catalog["ko"]["roles.developer_attachment.help"] == (
        "소스, SDK와 테스트 도구를 사용할 수 있는 개발 컨테이너를 추가합니다."
    )
    assert "mode.general" not in catalog["ko"]
    assert "mode.developer" not in catalog["ko"]
    assert "roles.developer.title" not in catalog["ko"]
    assert catalog["ko"]["app.title"] == "EleSim 설치 마법사"
    assert catalog["en"]["app.title"] == "EleSim Setup Wizard"
    assert 'data-i18n="app.title"' in html
    assert 'lang="en"' in html
    assert 'review.security' not in script
    assert 'review.turn' not in script
    assert '<img src="/icon.svg" alt="">' in html
    assert '<link rel="icon" href="/icon.svg" type="image/svg+xml">' in html
    assert "background: rgb(200 200 100);" in style
    assert not any(key.startswith("uninstall.") for key in catalog["ko"])
    assert not any(
        key.startswith(("network.", "dds.", "ssh.", "turn."))
        for key in catalog["ko"]
    )

    assert 'const steps = ["roles", "paths", "compute", "review", "install"];' in script
    assert 'data-step="mode"' not in html
    assert 'data-step-link="mode"' not in html
    assert "step.mode" not in catalog["ko"]
    roles_page = html.split('data-step="roles">', 1)[1].split('</section>', 1)[0]
    assert 'id="role-options"' in roles_page
    assert 'id="developer-attachment"' in roles_page
    assert 'id="developer-workspace-row"' in roles_page
    assert 'step === "roles" && byId("developer-attachment").checked' in script
    assert '"dds-security-profile"' not in script
    assert '"dds-security-provisioning"' not in script
    assert 'const roleOrder = ["sim", "pilot", "ui", "robot"];' in script
    assert 'data-step="network"' not in html
    assert 'data-step-link="network"' not in html
    assert 'data-i18n="network.manager.help"' not in html
    assert 'id="post-install-command"' in html
    assert 'id="tailscale-login-command-row"' in html
    assert 'id="dds-interface"' in html
    assert 'id="tailscale-login-command">elesim-tailscale login</code>' in html
    assert 'data-i18n="complete.tailscale.help"' in html
    assert catalog["en"]["complete.tailscale.help"] == (
        "If you need to use Tailscale, please login to get assigned your own IP."
    )
    assert catalog["ko"]["complete.tailscale.help"] == (
        "Tailscale을 사용할 시 로그인하여 IP를 할당받아야 합니다."
    )
    assert "source ~/.bashrc" in script
    assert 'id="register-path" type="checkbox" checked' in html
    assert ".command-row code" in style and "white-space: pre-wrap;" in style
    assert "elesim-connections</code>" in html
    assert '`${binDir}/elesim-connections && source ~/.bashrc && ${managerCleanup}`' not in script
    assert '`cd ${shellQuote(binDir)} && source ~/.bashrc${release}${developer}`' in script
    assert '" && ./elesim-release"' in script
    assert '" && ./elesim-dev"' in script
    assert 'docker rm elesim-manager' not in script
    assert "function updateTailscaleLoginCommand()" in script
    assert "usesDockerDesktop" in script
    assert "const shellQuote =" in script
    assert "const pendingManaged" not in script
    assert 'const defaultRoles = ["sim", "pilot", "ui"];' in script
    assert "data-preset" not in script
    assert "applyPreset" not in script
    assert "preset-bar" not in html
    assert not any(key.startswith("roles.preset.") for key in catalog["ko"])
    assert '"turn-credential-file"' not in script
    assert 'name="turn-mode"' not in html
    assert 'data-i18n="turn.managed.help"' not in html
    assert 'data-i18n="turn.external"' not in html
    assert 'id="turn-section"' not in html
    assert 'runtime_text_logs: {' in script
    assert 'byId("runtime-text-logs").checked' in script
    assert "router-host" not in script
    assert 'id="privileged-confirm-row"' not in html
    assert 'id="open-uninstall"' not in html
    assert 'id="uninstall-dialog"' not in html
    assert "jaeger" not in html.lower()
    assert "/api/uninstall/guide" not in script
    assert 'byId("close-installer").hidden = !atInstall;' in script
    assert 'id="close-installer"' in html and 'data-i18n="action.close" hidden disabled' in html
    assert "grid-template-columns: 120px minmax(0, 1fr) 120px;" in style
    assert ".navigation > #next-button,\n.navigation > #close-installer" in style
    assert ".choice:has(> input:checked)" in style
    assert ".developer-choice" not in style
    assert ".choice-radio" not in style
    assert 'name="edition"' not in html
    assert "checkedValue(\"edition\")" not in script
    assert "edition" not in script
    assert 'id="developer-attachment" type="checkbox"' in html
    assert 'id="developer-workspace" type="text"' in html
    assert 'developer_attachment: byId("developer-attachment").checked' in script
    assert "developer_workspace:" in script
    assert "developer_wslg: Boolean(context.capabilities.wslg_available)" in script
    assert '["review.attachment", summary.developer_attachment' in script
    assert '["review.workspace", summary.developer_workspace' in script


def test_context_defaults_to_original_invocation_directory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    invocation = tmp_path / "install-here"
    invocation.mkdir()
    app = WizardApplication(
        source_root=source,
        invocation_dir=invocation,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="feature",
        token="test-token",
        runner=lambda _request, _log: None,
    )

    context = app.context()

    assert context["defaults"]["prefix"] == str(invocation)
    assert context["defaults"]["bin_dir"] == str(invocation / "bin")
    assert context["defaults"]["developer_workspace"] == str(invocation)
    assert context["defaults"]["dds_security_profile"] == "sros2"
    assert context["defaults"]["dds_security_provisioning"] == "managed"
    assert context["repository"] == "owner/repo"
    assert context["ref"] == "feature"
    assert context["capabilities"]["robot_installable"] is False
    assert context["capabilities"]["wslg_available"] is True


def test_gui_developer_attachment_uses_unified_payload_contract(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    app = WizardApplication(
        source_root=source,
        invocation_dir=tmp_path,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="main",
        token="test-token",
        runner=lambda _request, _log: None,
    )
    payload = {
        "language": "ko",
        "roles": ["sim", "pilot"],
        "developer_attachment": True,
        "developer_workspace": str(workspace),
        "developer_wslg": True,
        "prefix": str(tmp_path / "install"),
        "bin_dir": str(tmp_path / "install/bin"),
        "gpu_mode": "cpu",
        "dds_security_profile": "sros2",
        "dds_security_provisioning": "managed",
        "turn_mode": "managed",
        "turn_realm": "elesim.local",
    }

    request = app.build_request(payload)
    summary = app.validate_request(payload)

    assert request.developer_attachment.enabled is True
    assert request.developer_attachment.wslg is True
    assert request.developer_attachment.workspace_path == workspace.resolve()
    assert summary["roles"] == ["sim", "pilot"]
    assert summary["developer_attachment"] is True
    assert summary["developer_workspace"] == str(workspace.resolve())


def test_gui_without_developer_attachment_keeps_roles_and_no_workspace(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    app = WizardApplication(
        source_root=source,
        invocation_dir=tmp_path,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="main",
        token="test-token",
        runner=lambda _request, _log: None,
    )
    payload = {
        "language": "en",
        "roles": ["pilot"],
        "developer_attachment": False,
        "developer_workspace": str(tmp_path / "ignored-workspace"),
        "developer_wslg": True,
        "prefix": str(tmp_path / "install"),
        "bin_dir": str(tmp_path / "install/bin"),
        "gpu_mode": "cpu",
        "dds_security_profile": "trusted-network",
        "turn_mode": "none",
    }

    summary = app.validate_request(payload)

    assert summary["roles"] == ["pilot"]
    assert summary["developer_attachment"] is False
    assert summary["developer_workspace"] == ""


def test_context_exposes_bootstrap_tailscale_interface_for_robot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ELESIM_HOST_TAILSCALE_INTERFACES", "tailscale0,tailscale1")
    source = tmp_path / "source"
    source.mkdir()
    app = WizardApplication(
        source_root=source,
        invocation_dir=tmp_path,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="main",
        token="test-token",
        runner=lambda _request, _log: None,
    )

    assert app.context()["tailscale"] == {
        "interfaces": ["tailscale0", "tailscale1"],
        "default_interface": "tailscale0",
    }


def test_gui_validation_reports_runtime_text_log_choice(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    app = WizardApplication(
        source_root=source,
        invocation_dir=tmp_path,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="main",
        token="test-token",
        runner=lambda _request, _log: None,
    )
    payload = {
        "language": "ko",
        "roles": ["sim"],
        "prefix": str(tmp_path / "install"),
        "bin_dir": str(tmp_path / "install/bin"),
        "gpu_mode": "cpu",
        "dds_security_profile": "sros2",
        "dds_security_provisioning": "managed",
        "turn_mode": "managed",
        "turn_url": "turn:203.0.113.10:3478?transport=udp",
        "turn_realm": "elesim.local",
        "turn_public_host": "203.0.113.10",
        "runtime_text_logs": {"enabled": False},
    }

    assert app.validate_request(payload)["runtime_text_logs"] is False


def test_gui_allows_trusted_sim_without_coturn(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    app = WizardApplication(
        source_root=source,
        invocation_dir=tmp_path,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="main",
        token="test-token",
        runner=lambda _request, _log: None,
    )
    payload = {
        "language": "ko",
        "roles": ["sim"],
        "prefix": str(tmp_path / "install"),
        "bin_dir": str(tmp_path / "install/bin"),
        "gpu_mode": "cpu",
        "dds_security_profile": "trusted-network",
        "turn_mode": "none",
    }

    summary = app.validate_request(payload)

    assert summary["security_profile"] == "trusted-network"
    assert summary["turn_mode"] == "none"


def test_directory_browser_cannot_escape_mounted_roots(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "a").mkdir()
    (home / "secret-key").write_text("not a directory", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (home / "outside-link").symlink_to(outside, target_is_directory=True)
    app = WizardApplication(
        source_root=home,
        invocation_dir=home,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="main",
        token="test-token",
        allowed_roots=(home,),
        runner=lambda _request, _log: None,
    )

    listing = app.list_directories(home)
    assert [item["name"] for item in listing["directories"]] == ["a"]
    with pytest.raises(PermissionError):
        app.list_directories(outside)


def test_wizard_http_has_directory_browser_but_no_ssh_probe(tmp_path: Path) -> None:
    (tmp_path / "workspace").mkdir()
    (tmp_path / "key").write_text("private", encoding="utf-8")
    app = WizardApplication(
        source_root=tmp_path,
        invocation_dir=tmp_path,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="main",
        token="test-token",
        allowed_roots=(tmp_path,),
        runner=lambda _request, _log: None,
    )
    server = WizardServer(("127.0.0.1", 0), app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(*server.server_address, timeout=2)
    try:
        connection.request("POST", "/api/ssh/fingerprint", body="{}")
        response = connection.getresponse()
        assert response.status == 401
        response.read()
        headers = {"X-Elesim-Token": "test-token"}
        connection.request("POST", "/api/ssh/fingerprint", body="{}", headers=headers)
        response = connection.getresponse()
        assert response.status == 404
        response.read()
        connection.request("GET", "/api/directories?files=1", headers=headers)
        response = connection.getresponse()
        assert response.status == 200
        listing = json.loads(response.read())
        assert [entry["name"] for entry in listing["directories"]] == ["workspace"]
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_gui_request_cannot_replace_bootstrap_source_root(tmp_path: Path) -> None:
    source = tmp_path / "trusted-source"
    source.mkdir()
    app = WizardApplication(
        source_root=source,
        invocation_dir=tmp_path,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="main",
        token="test-token",
        runner=lambda _request, _log: None,
    )
    payload = {
        "language": "ko",
        "roles": ["sim"],
        "prefix": str(tmp_path / "install"),
        "bin_dir": str(tmp_path / "install/bin"),
        "source_root": "/attacker/source",
        "gpu_mode": "cpu",
        "dds_domain_id": 3,
        "dds_security_profile": "sros2",
        "dds_security_provisioning": "managed",
        "turn_mode": "managed",
        "turn_url": "turn:203.0.113.10:3478?transport=udp",
        "turn_realm": "elesim.local",
        "turn_public_host": "203.0.113.10",
    }

    request = app.build_request(payload)

    assert request.source_root == source.resolve()


def test_running_install_can_be_cooperatively_cancelled(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    runner_started = threading.Event()
    continue_runner = threading.Event()

    def runner(_request, log) -> None:
        runner_started.set()
        continue_runner.wait(timeout=2)
        log("checkpoint")

    app = WizardApplication(
        source_root=source,
        invocation_dir=tmp_path,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="main",
        token="test-token",
        runner=runner,
    )
    payload = {
        "language": "ko",
        "roles": ["sim"],
        "prefix": str(tmp_path / "install"),
        "bin_dir": str(tmp_path / "install/bin"),
        "gpu_mode": "cpu",
        "dds_domain_id": 3,
        "dds_security_profile": "sros2",
        "dds_security_provisioning": "managed",
        "turn_mode": "managed",
        "turn_url": "turn:203.0.113.10:3478?transport=udp",
        "turn_realm": "elesim.local",
        "turn_public_host": "203.0.113.10",
    }

    app.start_install(payload)
    assert runner_started.wait(timeout=1)
    snapshot = app.cancel_install()
    assert snapshot["status"] == "cancelling"
    continue_runner.set()
    deadline = time.monotonic() + 2
    while app.job_snapshot()["status"] not in {"cancelled", "failed"}:
        assert time.monotonic() < deadline
        time.sleep(0.01)

    assert app.job_snapshot()["status"] == "cancelled"


@pytest.mark.parametrize("outside_field", ["dds_keystore", "ssh.identity_file"])
def test_gui_rejects_credential_and_identity_paths_outside_mounted_roots(
    tmp_path: Path, outside_field: str,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    source = home / "source"
    source.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    keystore = (outside if outside_field == "dds_keystore" else home) / "sros2"
    keystore.mkdir()
    identity = (outside if outside_field == "ssh.identity_file" else home) / "id_ed25519"
    identity.write_text("private", encoding="utf-8")
    app = WizardApplication(
        source_root=source,
        invocation_dir=home,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="main",
        token="test-token",
        allowed_roots=(home,),
        runner=lambda _request, _log: None,
    )
    payload = {
        "language": "ko",
        "roles": ["pilot"],
        "prefix": str(home / "install"),
        "bin_dir": str(home / "install/bin"),
        "gpu_mode": "cpu",
        "dds_security_profile": "sros2",
        "dds_keystore": str(keystore),
        "dds_enclave": "/elesim",
        "turn_mode": "none",
        "ssh": {
            "host": "sim.example.com",
            "port": 2222,
            "user": "operator",
            "remote_root": "/srv/elesim/secrets",
            "identity_file": str(identity),
            "accepted_fingerprint": "SHA256:test",
        },
    }

    rejected = keystore if outside_field == "dds_keystore" else identity
    with pytest.raises(PermissionError, match="outside installer roots") as error:
        app.build_request(payload)
    assert str(rejected) in str(error.value)


def test_gui_rejects_external_turn_relay_selection(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    source = home / "source"
    source.mkdir()
    app = WizardApplication(
        source_root=source,
        invocation_dir=home,
        capabilities=_capabilities(),
        repository="owner/repo",
        ref="main",
        token="test-token",
        allowed_roots=(home,),
        runner=lambda _request, _log: None,
    )
    payload = {
        "language": "ko",
        "roles": ["sim"],
        "prefix": str(home / "install"),
        "bin_dir": str(home / "install/bin"),
        "gpu_mode": "cpu",
        "dds_security_profile": "sros2",
        "dds_security_provisioning": "managed",
        "turn_mode": "external",
        "turn_url": "turn:relay.example.com:3478?transport=udp",
    }

    with pytest.raises(ValueError, match="managed TURN"):
        app.build_request(payload)


def test_cancellation_after_commit_does_not_report_completed_install_as_cancelled(tmp_path):
    committed = threading.Event()
    finish = threading.Event()

    def runner(_request, progress):
        progress.commit_installation()
        committed.set()
        assert finish.wait(timeout=2)
        progress("installation committed; final reporting")

    app = WizardApplication(
        source_root=tmp_path, invocation_dir=tmp_path,
        capabilities=_capabilities(), repository="owner/repo", ref="main",
        token="test-token", runner=runner,
    )
    app.start_install({
        "roles": ["sim"], "prefix": str(tmp_path / "install"),
        "bin_dir": str(tmp_path / "install/bin"), "gpu_mode": "cpu",
        "dds_security_profile": "trusted-network", "dds_security_provisioning": "none",
        "turn_mode": "none", "register_path": False,
    })
    assert committed.wait(timeout=2)
    app.cancel_install()
    finish.set()
    deadline = time.monotonic() + 2
    while app.job_snapshot()["status"] in {"running", "cancelling"}:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert app.job_snapshot()["status"] == "completed"


def test_install_failure_reaches_terminal_without_session_token(tmp_path, capsys):
    def runner(_request, log):
        log("[1/6] preparing")
        raise RuntimeError("HTTP 502 test-token")

    app = WizardApplication(
        source_root=tmp_path, invocation_dir=tmp_path, capabilities=_capabilities(),
        repository="owner/repo", ref="main", token="test-token", runner=runner,
    )
    app._run_install(SimpleNamespace())
    job = app.job_snapshot()
    assert job["status"] == "failed" and job["error"] == "HTTP 502 test-token"
    terminal = capsys.readouterr().err
    assert "Installation failed" in terminal and "HTTP 502" in terminal
    assert "test-token" not in terminal
