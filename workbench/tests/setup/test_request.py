from __future__ import annotations

from pathlib import Path

import pytest

from elesim_setup.capabilities import HostCapabilities
from elesim_setup.request import SetupRequest


def _capabilities(
    *,
    jetson: bool = False,
    docker_backend: str = "",
    docker_context: str = "",
    docker_engine_id: str = "",
    docker_endpoint: str = "",
    docker_host_override: str = "",
    wslg: bool = False,
) -> HostCapabilities:
    return HostCapabilities(
        architecture="aarch64" if jetson else "x86_64",
        os_id="ubuntu",
        os_version="22.04",
        jetson=jetson,
        robot_installable=jetson,
        developer_installable=not jetson,
        display_available=True,
        wslg_available=wslg,
        ssh_agent=True,
        gpu_devices=(),
        docker_backend=docker_backend,
        docker_context=docker_context,
        docker_engine_id=docker_engine_id,
        docker_endpoint=(
            docker_endpoint
            or ("unix:///var/run/docker.sock" if docker_context else "")
        ),
        docker_host_override=docker_host_override,
    )


def _payload(tmp_path: Path) -> dict[str, object]:
    return {
        "language": "ko",
        "edition": "general",
        "roles": ["sim", "pilot", "ui"],
        "prefix": str(tmp_path / "install"),
        "bin_dir": str(tmp_path / "install/bin"),
        "source_root": str(tmp_path / "source"),
        "gpu_mode": "inherit",
        "dds_system_id": "elesim",
        "dds_domain_id": 11,
        "dds_rmw_implementation": "rmw_cyclonedds_cpp",
        "dds_discovery_mode": "multicast",
        "dds_static_peers": "",
        "dds_interface": "",
        "dds_security_profile": "trusted-network",
        "dds_keystore": "",
        "dds_enclave": "",
        "sim_id": "sim-west",
        "pilot_id": "pilot-west",
        "ui_id": "ui-west",
        "robot_id": "robot-west",
        "turn_mode": "none",
        "turn_url": "",
        "register_path": False,
    }


def test_general_request_translates_to_router_free_state(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload.update({"repository": "lab/elesim", "ref": "refactoring"})
    request = SetupRequest.from_dict(payload).validate(_capabilities())
    state = request.to_install_state()

    assert state.install_mode == "container"
    assert state.roles == ("sim", "pilot", "ui")
    assert state.dds.domain_id == 11
    assert state.turn.mode == "none"
    assert state.runtime_text_logs.enabled is True
    assert state.network.ui_id == "ui-west"
    assert state.network.robot_id == "robot-west"
    assert state.source_repository == "lab/elesim"
    assert state.source_ref == "refactoring"


def test_general_request_selects_network_from_actual_docker_daemon(
    tmp_path: Path,
) -> None:
    request = SetupRequest.from_dict(_payload(tmp_path))
    desktop = _capabilities(
        docker_backend="docker-desktop",
        docker_context="default",
        docker_engine_id="desktop-engine-id",
    )
    native = _capabilities(
        docker_backend="native",
        docker_context="native-elesim",
        docker_engine_id="native-engine-id",
    )

    desktop_state = request.validate(desktop).to_install_state(desktop)
    native_state = request.validate(native).to_install_state(native)

    assert desktop_state.container_network.mode == "tailscale-sidecar"
    assert desktop_state.container_network.docker_context == "default"
    assert desktop_state.container_network.docker_engine_id == "desktop-engine-id"
    assert desktop_state.container_network.tailscale_hostname.startswith("elesim-")
    assert desktop_state.container_network.tailscale_state_path == (
        desktop_state.prefix_path / "secrets/tailscale"
    )
    assert native_state.container_network.mode == "direct-host"
    assert native_state.container_network.docker_context == "native-elesim"
    assert native_state.container_network.docker_engine_id == "native-engine-id"
    assert native_state.container_network.tailscale_hostname == ""

    second_payload = _payload(tmp_path)
    second_payload["prefix"] = str(tmp_path / "other-install")
    second = SetupRequest.from_dict(second_payload).to_install_state(desktop)
    assert (
        second.container_network.tailscale_hostname
        != desktop_state.container_network.tailscale_hostname
    )


@pytest.mark.parametrize(
    ("endpoint", "docker_host", "pattern"),
    (
        ("ssh://operator@docker.example", "", "remote Docker context"),
        ("tcp://docker.example:2376", "", "remote Docker context"),
        ("http://docker.example", "", "Unsupported Docker context endpoint"),
        ("unix:///var/run/docker.sock", "tcp://override:2376", "DOCKER_HOST"),
    ),
)
def test_general_request_rejects_nonlocal_or_overridden_docker_daemon(
    tmp_path: Path,
    endpoint: str,
    docker_host: str,
    pattern: str,
) -> None:
    capabilities = _capabilities(
        docker_backend="native",
        docker_context="unsafe",
        docker_engine_id="engine-id",
        docker_endpoint=endpoint,
        docker_host_override=docker_host,
    )

    with pytest.raises(ValueError, match=pattern):
        SetupRequest.from_dict(_payload(tmp_path)).validate(capabilities)


def test_general_request_defaults_use_connection_manager_endpoint_ids(
    tmp_path: Path,
) -> None:
    payload = _payload(tmp_path)
    for name in ("sim_id", "pilot_id", "ui_id", "robot_id"):
        payload.pop(name)

    state = SetupRequest.from_dict(payload).validate(_capabilities()).to_install_state()

    assert state.network.sim_id == "sim-default"
    assert state.network.pilot_id == "pilot-main"
    assert state.network.ui_id == "ui-main"
    assert state.network.robot_id == "robot-go2"


def test_robot_is_native_only_exclusive_and_requires_jetson(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["roles"] = ["robot"]
    payload["dds_interface"] = "tailscale0"
    request = SetupRequest.from_dict(payload)

    assert (
        request.validate(_capabilities(jetson=True))
        .to_install_state()
        .install_mode
        == "native"
    )
    with pytest.raises(ValueError, match="Jetson"):
        request.validate(_capabilities())

    payload["dds_interface"] = ""
    with pytest.raises(ValueError, match="inter-host EleSim DDS interface"):
        SetupRequest.from_dict(payload).validate(_capabilities(jetson=True))

    payload["roles"] = ["pilot", "robot"]
    payload["dds_interface"] = "tailscale0"
    payload.update(
        {
            "turn_mode": "external",
            "turn_url": "turn:relay.example:3478?transport=udp",
        }
    )
    mixed = SetupRequest.from_dict(payload).validate(_capabilities(jetson=True))
    container, robot = mixed.installation_requests()
    assert container.roles == ("pilot",)
    assert robot.roles == ("robot",)
    assert container.prefix != robot.prefix
    assert container.bin_dir != robot.bin_dir
    assert robot.to_install_state().install_mode == "native"
    assert container.to_install_state().install_mode == "container"
    assert robot.network.turn_urls == ()
    assert robot.turn.mode == "none"


def test_developer_attachment_preserves_runtime_roles_and_one_install_state(
    tmp_path: Path,
) -> None:
    payload = _payload(tmp_path)
    payload.update(
        {
            "developer_attachment": True,
            "developer_workspace": str(tmp_path / "source"),
        }
    )
    request = SetupRequest.from_dict(payload)

    state = request.validate(_capabilities()).to_install_state()

    assert state.roles == ("sim", "pilot", "ui")
    assert state.developer_attachment.enabled is True
    assert state.developer_attachment.workspace_path == (tmp_path / "source").resolve()
    assert state.runtime_text_logs.enabled is True
    with pytest.raises(ValueError, match="amd64"):
        request.validate(_capabilities(jetson=True))


def test_general_request_accepts_structured_runtime_text_log_opt_out(
    tmp_path: Path,
) -> None:
    payload = _payload(tmp_path)
    payload["runtime_text_logs"] = {"enabled": False}

    state = SetupRequest.from_dict(payload).validate(_capabilities()).to_install_state()

    assert state.runtime_text_logs.enabled is False


def test_legacy_developer_edition_is_rejected_with_migration_guidance(
    tmp_path: Path,
) -> None:
    payload = _payload(tmp_path)
    payload["edition"] = "developer"

    with pytest.raises(ValueError, match="developer attachment"):
        SetupRequest.from_dict(payload)


def test_developer_wslg_rejects_string_booleans(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload.update(
        {
            "developer_attachment": True,
            "developer_workspace": str(tmp_path / "source"),
            "developer_wslg": "false",
        }
    )

    with pytest.raises(ValueError, match="developer_wslg"):
        SetupRequest.from_dict(payload)


def test_developer_wslg_requires_detected_wslg_host(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload.update(
        {
            "developer_attachment": True,
            "developer_workspace": str(tmp_path / "source"),
            "developer_wslg": True,
        }
    )
    request = SetupRequest.from_dict(payload)

    with pytest.raises(ValueError, match="WSLg host"):
        request.validate(_capabilities())
    request.validate(_capabilities(wslg=True))


def test_sros2_requires_keystore_and_enclave(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["dds_security_profile"] = "sros2"

    with pytest.raises(ValueError, match="keystore"):
        SetupRequest.from_dict(payload).validate(_capabilities())

    payload["dds_keystore"] = str(tmp_path / "sros2")
    payload["dds_enclave"] = "/elesim"
    request = SetupRequest.from_dict(payload).validate(_capabilities())
    assert request.dds.security_profile == "sros2"


def test_managed_sros2_request_can_start_pending_but_not_in_developer(
    tmp_path: Path,
) -> None:
    payload = _payload(tmp_path)
    payload.update(
        {
            "dds_security_profile": "sros2",
            "dds_security_provisioning": "managed",
        }
    )

    request = SetupRequest.from_dict(payload).validate(_capabilities())
    state = request.to_install_state()
    assert state.dds.managed_security_pending is True

    payload.update({"edition": "developer", "roles": []})
    with pytest.raises(ValueError, match="Developer|developer"):
        SetupRequest.from_dict(payload).validate(_capabilities())


def test_static_discovery_requires_explicit_peer(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["dds_discovery_mode"] = "static"

    with pytest.raises(ValueError, match="peer"):
        SetupRequest.from_dict(payload).validate(_capabilities())

    payload["dds_static_peers"] = "192.0.2.10, sim.example.com"
    request = SetupRequest.from_dict(payload).validate(_capabilities())
    assert request.dds.static_peers == ("192.0.2.10", "sim.example.com")


def test_managed_turn_is_sim_owned_and_requires_sros2(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload.update(
        {
            "turn_mode": "managed",
            "turn_url": "turn:203.0.113.10:3478?transport=udp",
            "turn_realm": "sim.example.com",
            "turn_public_host": "203.0.113.10",
            "dds_security_profile": "sros2",
            "dds_keystore": str(tmp_path / "keystore"),
            "dds_enclave": "/elesim",
        }
    )

    request = SetupRequest.from_dict(payload).validate(_capabilities())
    assert request.turn.secret_file == str(
        (tmp_path / "install/secrets/turn.secret").resolve()
    )

    payload.update(
        {
            "dds_security_provisioning": "managed",
            "dds_keystore": "",
            "dds_enclave": "",
        }
    )
    managed = SetupRequest.from_dict(payload).validate(_capabilities())
    assert managed.dds.managed_security_pending is True

    payload["roles"] = ["pilot"]
    with pytest.raises(ValueError, match="Sim"):
        SetupRequest.from_dict(payload).validate(_capabilities())

    payload["roles"] = ["sim"]
    payload["dds_security_profile"] = "trusted-network"
    payload["dds_security_provisioning"] = "none"
    payload["dds_keystore"] = ""
    payload["dds_enclave"] = ""
    with pytest.raises(ValueError, match="sros2"):
        SetupRequest.from_dict(payload).validate(_capabilities())


def test_managed_turn_endpoint_can_be_pending_for_new_sim_install(
    tmp_path: Path,
) -> None:
    payload = _payload(tmp_path)
    payload.update(
        {
            "turn_mode": "managed",
            "turn_url": "",
            "turn_realm": "elesim.local",
            "turn_public_host": "",
            "dds_security_profile": "sros2",
            "dds_security_provisioning": "managed",
        }
    )

    request = SetupRequest.from_dict(payload).validate(_capabilities())

    assert request.to_install_state().managed_turn_pending is True


def test_external_turn_credentials_are_required_only_on_sim_host(
    tmp_path: Path,
) -> None:
    payload = _payload(tmp_path)
    payload.update(
        {
            "turn_mode": "external",
            "turn_url": "turn:relay.example.com:3478?transport=udp",
        }
    )
    with pytest.raises(ValueError, match="credential"):
        SetupRequest.from_dict(payload).validate(_capabilities())

    credentials = tmp_path / "turn.credentials.json"
    payload["turn_credential_file"] = str(credentials)
    request = SetupRequest.from_dict(payload).validate(_capabilities())
    assert request.turn.credential_path == credentials.resolve()

    payload["roles"] = ["pilot", "ui"]
    payload["turn_credential_file"] = ""
    request = SetupRequest.from_dict(payload).validate(_capabilities())
    assert request.turn.credential_path is None


def test_ssh_port_is_preserved_but_does_not_become_a_dds_setting(
    tmp_path: Path,
) -> None:
    payload = _payload(tmp_path)
    payload["ssh"] = {
        "host": "server.example",
        "port": 2222,
        "user": "operator",
        "remote_root": "/srv/elesim",
    }

    request = SetupRequest.from_dict(payload).validate(_capabilities())

    assert request.ssh.port == 2222
    assert request.dds.static_peers == ()
    assert "2222" not in str(request.to_install_state().to_dict()["dds"])


def test_required_paths_and_role_list_are_not_coerced(
    tmp_path: Path,
) -> None:
    payload = _payload(tmp_path)
    payload["prefix"] = ""
    with pytest.raises(ValueError, match="prefix"):
        SetupRequest.from_dict(payload)

    payload = _payload(tmp_path)
    payload["roles"] = "sim"
    with pytest.raises(ValueError, match="list"):
        SetupRequest.from_dict(payload)


def test_wizard_uses_prefix_bin_even_with_stale_command_directory(tmp_path):
    payload = _payload(tmp_path)
    payload["prefix"] = str(tmp_path / "new location")
    assert SetupRequest.from_dict(payload).bin_dir == tmp_path / "new location/bin"
    (tmp_path / "new location").mkdir()
    (tmp_path / "new location/bin").symlink_to(tmp_path / "other")
    with pytest.raises(ValueError, match="symlink"):
        SetupRequest.from_dict(payload)
