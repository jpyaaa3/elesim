from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from elesim_setup.instance_identity import image_reference, project_name
from elesim_setup.ownership import (
    DockerOwnership,
    OwnershipManifest,
    write_ownership_manifest,
)
from elesim_setup.release_publication import (
    ReleasePublicationError,
    publish_from_evidence,
)
import elesim_setup.release_publication as release_publication


INSTALL = "01234567-89ab-cdef-0123-456789abcdef"


def _ownership(state, images, install_name=""):
    state.prefix_path.mkdir(parents=True, exist_ok=True)
    state.bin_path.mkdir(parents=True, exist_ok=True)
    compose = state.prefix_path / "containers/compose.yaml"
    compose.parent.mkdir(exist_ok=True)
    compose.write_text("services: {}\n", encoding="utf-8")
    return write_ownership_manifest(
        prefix=state.prefix_path,
        bin_dir=state.bin_path,
        edition="general",
        inventory_roots=(state.prefix_path / "containers",),
        managed_roots=(state.prefix_path / "containers",),
        created_roots=(state.prefix_path, state.bin_path),
        wrapper_paths=(),
        docker=DockerOwnership(
            install_uuid=INSTALL,
            compose_file=str(compose),
            project=project_name(INSTALL, install_name=install_name),
            install_name=install_name,
            containers=(),
            local_images=tuple(images),
            context="test-context",
            engine_id="engine-a",
        ),
        install_uuid=INSTALL,
    )


def _inputs(
    local_state,
    tmp_path: Path,
    roles=("pilot", "sim"),
    *,
    owned_images: bool = True,
    install_name: str = "",
):
    state = local_state(roles=roles, source_repository="jpyaaa3/elesim")
    snapshot = state.prefix_path / "containers/runtime-snapshot"
    (snapshot / "data").mkdir(parents=True)
    (snapshot / "data/model.json").write_text("{}\n", encoding="utf-8")
    for role in roles:
        (snapshot / "config" / role).mkdir(parents=True)
        (snapshot / "config" / role / "runtime.yaml").write_text(
            f"role: {role}\n", encoding="utf-8"
        )
    evidence = state.prefix_path / "containers/build-evidence.json"
    role_values = {}
    from elesim_setup.readable_names import reserve_image_name
    for index, role in enumerate(roles, start=1):
        fingerprint = (chr(ord("a") + index) * 64)
        image_name = reserve_image_name(
            state.prefix_path / "containers/image-names.json", role, fingerprint
        ) if install_name else ""
        role_values[role] = {
            "image_reference": image_reference(INSTALL, role, fingerprint,
                                               install_name=install_name, image_name=image_name),
            "image_id": "sha256:" + (chr(ord("c") + index) * 64),
            "install_uuid": INSTALL,
            "build_fingerprint": fingerprint,
            "project": project_name(INSTALL, install_name=install_name),
        }
    evidence.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "install_uuid": INSTALL,
                "project": project_name(INSTALL, install_name=install_name),
                "platform": "linux/amd64",
                "roles": role_values,
            }
        ),
        encoding="utf-8",
    )
    ownership = _ownership(
        state,
        (
            (value["image_reference"] for value in role_values.values())
            if owned_images
            else ()
        ),
        install_name=install_name,
    )
    return state, ownership, snapshot, evidence


@pytest.mark.parametrize("install_name", ["", "quiet_otter"])
def test_publish_consumes_host_evidence_without_docker(local_state, tmp_path: Path, install_name):
    state, ownership, snapshot, evidence = _inputs(local_state, tmp_path, install_name=install_name)
    result = publish_from_evidence(
        state,
        ownership,
        source_revision="git-" + "d" * 40,
        runtime_snapshot=snapshot,
        evidence_path=evidence,
    )
    assert result.release_key == result.release_path.name
    assert json.loads((state.prefix_path / "maintenance/latest-release.json").read_text()) == {
        "install_uuid": ownership.install_uuid, "release_key": result.release_key,
    }
    assert result.already_published is False
    assert result.release_path.parent == state.prefix_path / "releases"
    assert (result.release_path / "data/data/model.json").is_file()
    replay = publish_from_evidence(
        state,
        ownership,
        source_revision="git-" + "d" * 40,
        runtime_snapshot=snapshot,
        evidence_path=evidence,
    )
    assert replay.release_key == result.release_key
    assert replay.already_published is True


def test_publish_records_new_install_scoped_images_for_uninstall(
    local_state, tmp_path: Path
):
    state, ownership, snapshot, evidence = _inputs(
        local_state, tmp_path, owned_images=False
    )
    result = publish_from_evidence(
        state,
        ownership,
        source_revision="git-" + "d" * 40,
        runtime_snapshot=snapshot,
        evidence_path=evidence,
    )
    updated = OwnershipManifest.load(ownership.path)
    assert updated.docker is not None
    assert {
        value["image_reference"]
        for value in json.loads(evidence.read_text(encoding="utf-8"))["roles"].values()
    }.issubset(updated.docker.local_images)
    assert result.release_path.is_dir()


def test_publish_accepts_role_specific_release_aliases(local_state, tmp_path: Path):
    source_revision = "git-" + "f" * 40
    state, ownership, snapshot, evidence = _inputs(
        local_state,
        tmp_path,
        roles=("pilot", "sim", "ui"),
        owned_images=False,
        install_name="quiet_otter",
    )
    payload = json.loads(evidence.read_text(encoding="utf-8"))
    fingerprints = {
        role: values["build_fingerprint"]
        for role, values in payload["roles"].items()
    }
    from elesim_setup.readable_names import reserve_role_release_name

    aliases = {}
    choices = iter(("silver_pigeon", "bright_fox", "calm_eagle"))
    for role, fingerprint in fingerprints.items():
        aliases[role] = reserve_role_release_name(
            state.prefix_path / "containers/image-names.json",
            source_revision,
            role,
            fingerprint,
            release_publication.runtime_data_digest(snapshot),
            generate=lambda: next(choices),
        )
    for role, values in payload["roles"].items():
        values["image_reference"] = image_reference(
            INSTALL,
            role,
            values["build_fingerprint"],
            install_name="quiet_otter",
            image_name=aliases[role],
        )
    evidence.write_text(json.dumps(payload), encoding="utf-8")
    result = publish_from_evidence(
        state,
        ownership,
        source_revision=source_revision,
        runtime_snapshot=snapshot,
        evidence_path=evidence,
    )
    assert result.release_path.is_dir()
    manifest = json.loads((result.release_path / "manifest.json").read_text())
    assert manifest["role_images"] == {
        role: f"elesim/{role}:quiet_otter-{aliases[role]}"
        for role in ("pilot", "sim", "ui")
    }
    # Successful publication keeps its reservation stable, so replay remains
    # the same immutable release rather than minting another tag.
    for role, fingerprint in fingerprints.items():
        next_alias = reserve_role_release_name(
            state.prefix_path / "containers/image-names.json",
            source_revision, role, fingerprint,
            release_publication.runtime_data_digest(snapshot),
        )
        assert next_alias == aliases[role]
    # Replaying publication repairs/reports the existing release, not a new one.
    replay = publish_from_evidence(
        state, ownership, source_revision=source_revision,
        runtime_snapshot=snapshot, evidence_path=evidence,
    )
    assert replay.release_key == result.release_key
    assert replay.already_published is True


    # A new commit and runtime snapshot publish another immutable manifest.
    # Only Pilot's image changed.
    previous_bytes = (result.release_path / "manifest.json").read_bytes()
    revision = "git-" + "1" * 40
    (snapshot / "data/model.json").write_text('{"version": 2}')
    pilot = payload["roles"]["pilot"]
    pilot["build_fingerprint"] = "7" * 64
    pilot["image_id"] = "sha256:" + "8" * 64
    for role, values in payload["roles"].items():
        alias = reserve_role_release_name(
            state.prefix_path / "containers/image-names.json", revision, role,
            values["build_fingerprint"], release_publication.runtime_data_digest(snapshot),
        )
        values["image_reference"] = image_reference(
            INSTALL, role, values["build_fingerprint"], install_name="quiet_otter", image_name=alias,
        )
    evidence.write_text(json.dumps(payload))
    update = publish_from_evidence(
        state, OwnershipManifest.load(ownership.path), source_revision=revision,
        runtime_snapshot=snapshot, evidence_path=evidence,
    )
    assert update.release_key != result.release_key
    assert (result.release_path / "manifest.json").read_bytes() == previous_bytes
    current = json.loads((update.release_path / "manifest.json").read_text())
    assert current["source_revision"] == revision
    assert current["role_images"]["pilot"] != manifest["role_images"]["pilot"]
    for role in ("sim", "ui"):
        assert current["role_images"][role] == manifest["role_images"][role]
        assert current["image_ids"][role] == manifest["image_ids"][role]


def test_publish_accepts_intermediate_shared_alias_for_migration(local_state, tmp_path: Path):
    source_revision = "git-" + "e" * 40
    state, ownership, snapshot, evidence = _inputs(
        local_state,
        tmp_path,
        roles=("pilot", "sim"),
        owned_images=False,
        install_name="quiet_otter",
    )
    payload = json.loads(evidence.read_text(encoding="utf-8"))
    fingerprints = {
        role: values["build_fingerprint"]
        for role, values in payload["roles"].items()
    }
    from elesim_setup.readable_names import reserve_name, release_reservation_identity

    alias = reserve_name(
        state.prefix_path / "containers/image-names.json",
        "releases",
        release_reservation_identity(source_revision, tuple(payload["roles"]), fingerprints,
                                     release_publication.runtime_data_digest(snapshot)),
        generate=lambda: "silver_pigeon",
    )
    for role, values in payload["roles"].items():
        values["image_reference"] = image_reference(
            INSTALL,
            role,
            values["build_fingerprint"],
            install_name="quiet_otter",
            image_name=alias,
        )
    evidence.write_text(json.dumps(payload), encoding="utf-8")
    result = publish_from_evidence(
        state,
        ownership,
        source_revision=source_revision,
        runtime_snapshot=snapshot,
        evidence_path=evidence,
    )
    assert result.release_path.is_dir()
    manifest = json.loads((result.release_path / "manifest.json").read_text())
    assert manifest["role_images"] == {
        role: f"elesim/{role}:quiet_otter-{alias}"
        for role in ("pilot", "sim")
    }


def test_publication_failure_does_not_append_image_ownership(
    local_state, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, ownership, snapshot, evidence = _inputs(
        local_state, tmp_path, owned_images=False
    )
    before = ownership.path.read_bytes()

    def fail_publish(*_args, **_kwargs):
        raise OSError("injected publication failure")

    monkeypatch.setattr(release_publication, "publish_release", fail_publish)
    with pytest.raises(OSError, match="injected publication"):
        publish_from_evidence(
            state,
            ownership,
            source_revision="git-" + "d" * 40,
            runtime_snapshot=snapshot,
            evidence_path=evidence,
        )

    assert ownership.path.read_bytes() == before


def test_ownership_failure_after_publication_is_explicit_and_retryable(
    local_state, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, ownership, snapshot, evidence = _inputs(
        local_state, tmp_path, owned_images=False
    )
    original_append = release_publication.append_docker_image_ownership
    calls = 0

    def fail_once(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("injected ownership failure")
        return original_append(**kwargs)

    monkeypatch.setattr(
        release_publication, "append_docker_image_ownership", fail_once
    )
    with pytest.raises(ReleasePublicationError, match="published but image ownership"):
        publish_from_evidence(
            state,
            ownership,
            source_revision="git-" + "d" * 40,
            runtime_snapshot=snapshot,
            evidence_path=evidence,
        )

    published = tuple((state.prefix_path / "releases").iterdir())
    release_dirs = [path for path in published if path.is_dir()]
    assert len(release_dirs) == 1
    assert OwnershipManifest.load(ownership.path).docker.local_images == ()

    monkeypatch.setattr(
        release_publication, "append_docker_image_ownership", original_append
    )
    result = publish_from_evidence(
        state,
        ownership,
        source_revision="git-" + "d" * 40,
        runtime_snapshot=snapshot,
        evidence_path=evidence,
    )
    assert result.release_path.is_dir()
    repaired = OwnershipManifest.load(ownership.path)
    assert repaired.docker is not None
    assert len(repaired.docker.local_images) == 2


@pytest.mark.parametrize(
    "mutate, expected_error",
    [
        pytest.param(lambda roles: roles.update(extra=roles["pilot"]), "roles must exactly match", id="extra-role"),
        pytest.param(lambda roles: roles.pop("sim"), "roles must exactly match", id="missing-sim"),
        pytest.param(
            lambda roles: roles["pilot"].update(image_reference="elesim/pilot:local"),
            "pilot image reference", id="wrong-image-reference",
        ),
        pytest.param(
            lambda roles: roles["pilot"].update(image_id="sha256:short"),
            r"pilot\.image_id", id="short-image-id",
        ),
        pytest.param(
            lambda roles: roles["pilot"].update(build_fingerprint="A" * 64),
            r"pilot\.build_fingerprint", id="uppercase-fingerprint",
        ),
    ],
)
def test_rejects_malformed_or_non_exact_evidence(local_state, tmp_path: Path, mutate, expected_error):
    state, ownership, snapshot, evidence = _inputs(local_state, tmp_path)
    payload = json.loads(evidence.read_text(encoding="utf-8"))
    mutate(payload["roles"])
    evidence.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ReleasePublicationError, match=expected_error):
        publish_from_evidence(
            state,
            ownership,
            source_revision="sha256-" + "e" * 64,
            runtime_snapshot=snapshot,
            evidence_path=evidence,
        )


@pytest.mark.parametrize(
    "install_uuid, revision, expected_error",
    [
        pytest.param(
            "fedcba98-7654-3210-fedc-ba9876543210", "git-" + "d" * 40,
            "another install/project", id="foreign-evidence-install",
        ),
        pytest.param(INSTALL, "not-a-revision", "source_revision", id="invalid-revision"),
    ],
)
def test_rejects_foreign_identity_and_revision(
    local_state, tmp_path: Path, install_uuid, revision, expected_error,
):
    state, ownership, snapshot, evidence = _inputs(local_state, tmp_path)
    payload = json.loads(evidence.read_text(encoding="utf-8"))
    payload["install_uuid"] = install_uuid
    evidence.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ReleasePublicationError, match=expected_error):
        publish_from_evidence(
            state,
            ownership,
            source_revision=revision,
            runtime_snapshot=snapshot,
            evidence_path=evidence,
        )


@pytest.mark.parametrize(
    "invalid, expected_error",
    [
        ("symlink", "symlink"),
        ("fifo", "build evidence must be an unlinked regular file"),
        ("hardlink", "build evidence must be an unlinked regular file"),
        ("outside-snapshot", "runtime snapshot must be inside the install prefix"),
    ],
)
def test_rejects_unsafe_publication_path(local_state, tmp_path: Path, invalid, expected_error):
    state, ownership, snapshot, evidence = _inputs(local_state, tmp_path)
    if invalid == "outside-snapshot":
        snapshot = tmp_path
    else:
        outside = evidence.rename(tmp_path / "outside.json")
        if invalid == "symlink":
            evidence.symlink_to(outside)
        elif invalid == "fifo":
            os.mkfifo(evidence)
        else:
            evidence.hardlink_to(outside)

    with pytest.raises(ReleasePublicationError, match=expected_error):
        publish_from_evidence(
            state,
            ownership,
            source_revision="git-" + "a" * 40,
            runtime_snapshot=snapshot,
            evidence_path=evidence,
        )
    assert not (state.prefix_path / "releases").exists()
