from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from elesim_sim.config import load_runtime_role_config


REPO_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "payload").is_dir())
CONFIG_DIR = REPO_ROOT / "payload" / "config" / "sim"


def test_loopback_runtime_uses_trusted_network_dds_without_turn_secret() -> None:
    config = load_runtime_role_config(CONFIG_DIR / "runtime.yaml")

    assert config.dds.system_id == "elesim"
    assert config.dds.network_interface == "lo"
    assert config.dds.security_profile == "trusted-network"
    assert config.streams["rgbd_topic"] == "/elesim/sim_default/rgbd/frame"
    assert config.turn.static_auth_secret_file is None
    assert config.turn.credential_file is None
    assert config.mirror_robot_id == ""


@pytest.mark.parametrize("source", ["robot-a", "", 12, "sim-default", "bad id"])
def test_mirror_requires_an_explicit_valid_robot_endpoint(tmp_path, source):
    raw = yaml.safe_load((CONFIG_DIR / "runtime.yaml").read_text())
    raw["runtime"]["mirror_robot_id"] = source
    path = tmp_path / "runtime.yaml"
    path.write_text(yaml.safe_dump(raw))
    if source in ("robot-a", ""):
        assert load_runtime_role_config(path).mirror_robot_id == source
    else:
        reason = {
            12: "mirror_robot_id must be a string",
            "sim-default": "Sim cannot mirror itself",
            "bad id": "endpoint_id must not contain whitespace",
        }[source]
        with pytest.raises(ValueError, match=reason):
            load_runtime_role_config(path)


def test_public_runtime_uses_static_dds_peer_sros2_and_managed_turn() -> None:
    config = load_runtime_role_config(CONFIG_DIR / "runtime.public.example.yaml")

    assert config.dds.discovery_mode == "static"
    assert config.dds.static_peers == ("10.10.0.2",)
    assert config.dds.security_profile == "sros2"
    assert config.turn.urls == ("turn:sim.example.com:3478?transport=udp",)
    assert config.turn.realm == "sim.example.com"
    assert str(config.turn.static_auth_secret_file).endswith("turn.secret")
    assert config.turn.credential_file is None
