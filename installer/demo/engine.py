"""Build and select only images owned by this installation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .artifact import copy_item
from .ownership import read_record


def invoke(argv, *, capture=False, check=True, **kwargs):
    env = dict(os.environ)
    env.pop("DOCKER_HOST", None)
    env.pop("DOCKER_CONTEXT", None)
    return subprocess.run(list(map(str, argv)), text=True, capture_output=capture, check=check,
                          env=env, **kwargs)


def output(argv):
    return invoke(argv, capture=True).stdout.strip()


OWNER = "io.elesim.demo.owner"
RELEASE = "io.elesim.demo.release"
ROLE = "io.elesim.demo.role"


def labels(installation, role, key):
    return {OWNER: installation.owner, ROLE: role, RELEASE: key}


def assert_labels(metadata, expected):
    actual = metadata["Config"].get("Labels") or {}
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError("Docker resource ownership mismatch")


class Engine:
    def __init__(self, installation, *, create=False):
        self.installation = installation
        context = output(["docker", "context", "show"])
        if context != "default" and not re.fullmatch("[A-Za-z0-9_.-]+", context):
            raise ValueError("Invalid Docker context")
        self.docker = ["docker", "--context", context]
        info = json.loads(output([*self.docker, "info", "--format", "{{json .}}"]))
        if not info.get("ID"):
            raise ValueError("Cannot determine Docker Engine ID")
        self.pin = {"context": context, "id": info["ID"]}
        installation.pin_engine(self.pin, create=create)
        self.desktop = "docker desktop" in info["OperatingSystem"].lower()

    def inspect(self, kind, ref, *, optional=False):
        result = invoke([*self.docker, kind, "inspect", ref], capture=True, check=False)
        if optional and result.returncode and "no such" in result.stderr.lower():
            return None
        result.check_returncode()
        return json.loads(result.stdout)[0]

    def _known_install(self, path):
        prefix = Path(path).resolve(strict=True)
        record = read_record(prefix/"install-ownership.json")
        docker = record["docker"]
        if (record["prefix_realpath"] != str(prefix) or record["install_uuid"] != docker["install_uuid"]
                or {"context": docker["context"], "id": docker["engine_id"]} != self.pin):
            raise ValueError("Source installation or Docker Engine does not match")
        return docker

    def sidecar(self, prefix, address):
        if not prefix:
            raise ValueError("Set desktop_install to the local Tailscale installation")
        known = self._known_install(prefix)
        name = known["project"] + "-tailscale"
        if name not in known["containers"]:
            raise ValueError("No owned Tailscale sidecar at this installation")
        meta = self.inspect("container", name)
        assert_labels(meta, {"io.elesim.install_uuid": known["install_uuid"],
                             "com.docker.compose.project": known["project"],
                             "com.docker.compose.service": "tailscale",
                             "com.docker.compose.project.config_files": known["compose_file"]})
        if not meta["State"]["Running"] or meta["State"]["Health"]["Status"] != "healthy":
            raise ValueError("Start the existing Tailscale sidecar first")
        ip = output([*self.docker, "exec", meta["Id"], "tailscale",
                     "--socket=/tmp/tailscaled.sock", "ip", "-4"])
        if ip != address:
            raise ValueError(f"Use sidecar DDS address {ip} instead of host address {address}")
        return meta["Id"]

    def verified_image(self, role, key, pin):
        image = self.inspect("image", pin["ref"])
        expected = labels(self.installation, role, key)
        expected[OWNER] = pin.get("origin", self.installation.owner)
        assert_labels(image, expected)
        if image["Id"] != pin["id"]:
            raise ValueError(f"Image changed for {role}. Check the frozen release")
        return image

    def build(self, role, key, release, prefix, base):
        if not base or not prefix:
            raise ValueError(f"Specify --base-install and --base {role}=<local role image>")
        known = self._known_install(prefix)
        if base not in known["local_images"]:
            raise ValueError(f"Unowned role image {base}")
        source = self.inspect("image", base)
        assert_labels(source, {"io.elesim.install_uuid": known["install_uuid"],
                               "com.docker.compose.service": role})
        fingerprint = source["Config"]["Labels"].get("io.elesim.build_fingerprint")
        if not fingerprint:
            raise ValueError("Missing dependency build fingerprint")
        tag = self.installation.project + "-" + role + ":" + key
        expected = labels(self.installation, role, key)
        existing = self.inspect("image", tag, optional=True)
        if existing is None:
            with tempfile.TemporaryDirectory(prefix="context-", dir=self.installation.root) as tmp:
                root = Path(tmp)
                for name in ("wheels", "config", "data"):
                    if (release/name).exists():
                        copy_item(release/name, root/name)
                (root/"data").mkdir(exist_ok=True)
                for name in ("Dockerfile", "demo-entry"):
                    copy_item(Path(__file__).parent/name, root/name)
                cmd = [*self.docker, "build", "--pull=false", "--network=none", "--tag", tag,
                       "--build-arg", f"BASE={base}", "--build-arg", f"ROLE={role}"]
                # Base images carry ownership labels from the dependency install.
                # Its lifecycle tools must never identify a demo image as theirs.
                ownership = {"io.elesim.install_uuid": self.installation.owner,
                             "io.elesim.build_fingerprint": key,
                             "com.docker.compose.project": self.installation.project + "-" + role,
                             "com.docker.compose.service": role}
                for name, value in {**expected, **ownership}.items():
                    cmd.extend(["--label", f"{name}={value}"])
                invoke([*cmd, root])
        image = self.inspect("image", tag)
        assert_labels(image, expected)
        layers = source["RootFS"]["Layers"]
        if image["RootFS"]["Layers"][:len(layers)] != layers:
            raise ValueError(f"Base changed during {role} build")
        return dict(ref=tag, id=image["Id"], base_id=source["Id"], base_fingerprint=fingerprint)
