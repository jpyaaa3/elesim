from __future__ import annotations

import hashlib

import pytest

from elesim_setup.instance_identity import (
    CONTAINER_NAMING_SYSTEM,
    container_name,
    image_reference,
    installation_container_name,
    instance_container_name,
    manager_container_name,
    project_name,
    parse_scoped_identity,
    service_key,
    system_container_name,
)


INSTALL = "01234567-89ab-cdef-0123-456789abcdef"


def test_project_and_container_names_are_install_scoped_and_bounded() -> None:
    project = project_name(INSTALL)
    assert project == "elesim-runtime-0123456789abcdef0123456789abcdef"
    assert container_name(INSTALL, "pilot-main").startswith(
        "elesim-0123456789abcdef0123456789abcdef-pilot-main-"
    )
    assert len(container_name(INSTALL, "pilot-main")) <= 128
    assert project_name("01234567-89ab-cdef-0123-456789abcdea") != project


def test_service_key_is_readable_and_contains_full_tuple_digest() -> None:
    key = service_key("pilot_a", "camera-left")
    expected = hashlib.sha256(b"pilot_a\0camera-left").hexdigest()
    assert key.startswith("svc-pilot_a-camera-left-")
    assert key.endswith(expected)
    assert len(key) <= 128
    assert service_key("pilot_a", "camera_left") != key


def test_system_container_aliases_are_readable_and_role_scoped() -> None:
    assert system_container_name(
        "test", "pilot", install_name="quick_fox"
    ) == "elesim-quick_fox-test-pilot"
    assert installation_container_name("quick", "dev") == "elesim-quick-dev"
    assert instance_container_name(
        INSTALL,
        "test",
        "pilot",
        "pilot-main",
        install_name="quick_fox",
        naming=CONTAINER_NAMING_SYSTEM,
    ) == "elesim-quick_fox-test-pilot"
    assert instance_container_name(
        INSTALL,
        "test",
        "pilot",
        "pilot-main",
    ) == container_name(INSTALL, service_key("test", "pilot-main"))


def test_image_reference_has_install_and_fingerprint_scope() -> None:
    image = image_reference(INSTALL, "pilot", "a" * 64)
    assert image == "elesim/pilot:0123456789abcdef0123456789abcdef-" + "a" * 64
    assert ":local" not in image
    assert image_reference(INSTALL, "pilot", "b" * 64) != image


@pytest.mark.parametrize("install_name,image_name", [
    ("quick", "lion"), ("quick2", "lion123"),
    ("quiet_otter", "lion2"), ("quiet_otter", "calm_eagle"),
])
def test_short_and_legacy_image_names(install_name: str, image_name: str) -> None:
    assert image_reference(
        INSTALL, "sim", "a" * 64,
        install_name=install_name, image_name=image_name,
    ) == f"elesim/sim:{install_name}-{image_name}"


def test_readable_image_reference_keeps_validated_internal_identity() -> None:
    with pytest.raises(ValueError, match="image_name"):
        image_reference(INSTALL, "sim", "a" * 64, install_name="quiet_otter")
    with pytest.raises(ValueError, match="fingerprint"):
        image_reference(INSTALL, "sim", "bad", install_name="quiet_otter", image_name="calm_eagle")


def test_manager_container_name_is_unique_per_system() -> None:
    alpha = manager_container_name(INSTALL, "alpha")
    beta = manager_container_name(INSTALL, "beta")
    assert alpha == "elesim-0123456789abcdef0123456789abcdef-manager-alpha"
    assert beta != alpha
    assert len(alpha) <= 128


def test_scoped_identity_accepts_optional_readable_name_and_legacy_shape() -> None:
    value = {
        "schema_version": 1,
        "install_uuid": INSTALL,
        "project": project_name(INSTALL),
        "install_name": "quiet_otter",
    }
    assert parse_scoped_identity(value) == {
        "install_uuid": INSTALL,
        "project": project_name(INSTALL),
        "install_name": "quiet_otter",
    }
    assert parse_scoped_identity({key: value[key] for key in value if key != "install_name"}) == {
        "install_uuid": INSTALL,
        "project": project_name(INSTALL),
    }


@pytest.mark.parametrize(
    "function,args,field",
    [
        (project_name, ("01234567-89AB-cdef-0123-456789abcdef",), "install_uuid"),
        (project_name, ("0123456789abcdef0123456789abcdef",), "install_uuid"),
        (service_key, ("Pilot", "endpoint"), "system_id"),
        (service_key, ("pilot", "endpoint/slash"), "endpoint_id"),
        (container_name, (INSTALL, "bad service"), "service"),
        (image_reference, (INSTALL, "pilot", "tag:local"), "fingerprint"),
        (image_reference, (INSTALL, "pilot", "A" * 64), "fingerprint"),
        (manager_container_name, (INSTALL, "System"), "system_id"),
    ],
)
def test_identity_inputs_fail_closed(function, args, field) -> None:
    with pytest.raises(ValueError, match=field):
        function(*args)
