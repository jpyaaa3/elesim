from __future__ import annotations

import re
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
VERSION = "0.3.0"
PROJECTS = {
    "payload/runtime/common/protocol/pyproject.toml": "elesim-protocol",
    "payload/runtime/docker/pilot/app/pyproject.toml": "elesim-pilot",
    "payload/runtime/docker/ui/app/pyproject.toml": "elesim-ui",
    "payload/runtime/docker/sim/app/pyproject.toml": "elesim-sim",
    "payload/runtime/native/robot/app/pyproject.toml": "elesim-robot",
    "payload/runtime/docker/setup/app/pyproject.toml": "elesim-setup",
    "model/pyproject.toml": "elesim-model-builder",
}
EXPORTED_VERSIONS = (
    "payload/runtime/common/protocol/elesim_protocol/__init__.py",
    "payload/runtime/docker/setup/app/elesim_setup/__init__.py",
)


@pytest.mark.parametrize("relative,name", PROJECTS.items(), ids=PROJECTS.values())
def test_project_identity_and_exact_internal_pins(relative, name):
    with (ROOT / relative).open("rb") as source:
        project = tomllib.load(source)["project"]
    assert (project["name"], project["version"]) == (name, VERSION), relative
    expected = [] if name == "elesim-protocol" else [f"elesim-protocol=={VERSION}"]
    if name == "elesim-model-builder":
        expected.append(f"elesim-pilot=={VERSION}")
    internal = [dep for dep in project.get("dependencies", ())
                if canonicalize_name(Requirement(dep).name).startswith("elesim-")]
    assert internal == expected, relative


def test_exported_versions_match_project_versions() -> None:
    pattern = re.compile(r'^__version__ = "([^"]+)"$', flags=re.MULTILINE)

    for relative in EXPORTED_VERSIONS:
        text = (ROOT / relative).read_text(encoding="utf-8")
        match = pattern.search(text)
        assert match is not None
        assert match.group(1) == VERSION


def test_deployed_dtls_stack_matches_the_two_stream_media_test_environment() -> None:
    lock_root = ROOT / "payload/runtime/docker"
    for package in ("aiortc", "cryptography", "pyOpenSSL"):
        versions = []
        for role in ("sim", "ui", "dev"):
            lock = lock_root / role / "requirements.lock"
            pins = re.findall(
                rf"^{package}==([0-9]+(?:\.[0-9]+)+)$",
                lock.read_text(encoding="utf-8"), flags=re.MULTILINE | re.IGNORECASE,
            )
            assert len(pins) == 1, f"{role} must pin exactly one {package} version"
            versions.append(pins[0])
        assert len(set(versions)) == 1, f"{package} differs across Sim/UI/dev: {versions}"
