"""Read-only verifier for the separate exhibition package. No selected source is imported."""
from __future__ import annotations

import argparse
from email.parser import BytesParser
import hashlib
from ipaddress import IPv4Address, IPv4Network
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
from uuid import UUID
import zipfile

from .releases import _open_regular_file, _reject_symlinked_ancestors


PROFILE = "standalone-d100"
REVISION = "42f9be9eb71157cb1ccf9a464b72e8d190c5538a"
VERSION = "0.3.0"
ROLES = ("ui", "pilot", "sim", "robot")
_HOSTS = {"ui": ("ui",), "compute": ("pilot", "sim")}
_ENTRIES = {
    "ui": ["python3", "-m", "elesim_ui.demo", "--config", "/demo/runtime.yaml"],
    "pilot": ["python3", "-m", "elesim_pilot.demo", "--config", "/opt/elesim/config/config.yaml",
              "--runtime-config", "/demo/runtime.yaml"],
    "sim": ["python3", "-m", "elesim_sim.main", "--demo", "--mode", "remote",
            "--config", "/opt/elesim/config/config.yaml", "--runtime-config", "/demo/runtime.yaml"],
}
# Reviewed release inputs and uncompressed wheel entries, including dist-info.
# Repacking a ZIP with different timestamps does not change this identity.
_SOURCE = "2203b0c94e8d4c5f25c639ef2bd74b86f07e328729211fc8291e8773ce2db55d"
_PACKAGE = "aaeddc7adc74d308a53470e292c5616d53c41d0193277816ec0dd37e27f9ff6e"
_WHEELS = {
    "pilot": "b652fcb0741cbae6e5dfc8a59a3771ef711523fcd5ff3228b9c66d748dd9c5dd",
    "sim": "32e186c333119f3a5f950cc3d9affeb6332a97d491e5061cb1470794ff2ac771",
    "ui": "c811814a2ac604ec770a35b834323635f9dffd5af44253546802c320b9b9a676",
    "robot": "1dbc9fd9b004ee4cfdb59b16050e9d1c6e66559465147eb8b311659822aa061e",
    "protocol": "c4e7a0f00f953894b1234cf7e0d45105387cc7e017e3339955f18d130ea27989",
}
_FORWARD = "3fc440612e8cde8eb0c2485f08b7fe91ef9f7cce1b7389dc290ead773e39fde3"
_RETURN = "dd31b331db3e6c04e7663cef74d21012bc2f171ec84fd22e1984b210dd95e6f6"


def require_standard_source(root: Path) -> None:
    """The normal image entrypoints would silently run the full application."""
    if any((root / name).exists() for name in (
        "installer/demo", "demo.example.yaml", "payload/runtime/common/protocol/elesim_protocol/demo.py",
        "payload/runtime/docker/ui/app/elesim_ui/demo.py",
        "payload/runtime/docker/pilot/app/elesim_pilot/demo.py",
        "payload/runtime/docker/sim/app/elesim_sim/demo_d100.f32",
        "payload/runtime/native/robot/app/elesim_robot/demo.py",
    )):
        raise ValueError("standalone D100 package requires its own launch profile; scoped activation unavailable")


def _identity(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _record(path: Path) -> dict:
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("duplicate key in demo record")
        return dict(items)

    with _open_regular_file(path) as stream:
        if os.fstat(stream.fileno()).st_size > 2**20:
            raise ValueError("oversized demo record")
        record = json.load(stream, object_pairs_hook=unique)
    if not isinstance(record, dict):
        raise ValueError("expected a demo record")
    return record


def _inventory(root: Path, inputs: tuple[str, ...]) -> dict:
    _reject_symlinked_ancestors(root)
    result = {}
    for item in inputs:
        base = root / item
        _reject_symlinked_ancestors(base)
        for path in (base, *base.rglob("*")):
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                continue
            if not stat.S_ISREG(mode):
                raise ValueError(f"unsupported demo file: {path.name}")
            result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _project(source: Path, role: str) -> Path:
    runtime = source / "payload/runtime"
    if role == "protocol":
        return runtime / "common/protocol"
    return runtime / ("native" if role == "robot" else "docker") / role / "app"


def _check_wheel(path: Path, source: Path, role: str) -> None:
    package = "elesim_" + role
    metadata = f"{package}-{VERSION}.dist-info"
    if path.name != f"{package}-{VERSION}-py3-none-any.whl":
        raise ValueError(f"{role}: unexpected wheel name")
    with zipfile.ZipFile(path) as wheel:
        entries = wheel.infolist()
        if len(entries) > 512 or sum(i.file_size for i in entries) > 32 * 1024**2:
            raise ValueError(f"{role}: oversized wheel")
        files = {}
        for item in entries:
            name = item.filename
            member = PurePosixPath(name)
            if (not member.parts or member.as_posix() != name or member.is_absolute() or ".." in member.parts
                    or member.parts[0] not in {package, metadata} or "\\" in name or name in files
                    or stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG)):
                raise ValueError(f"{role}: invalid wheel member")
            data = wheel.read(item)
            if member.parts[0] == package and data != (_project(source, role) / name).read_bytes():
                raise ValueError(f"{role}: wheel source mismatch at {name}")
            files[name] = hashlib.sha256(data).hexdigest()
        info = BytesParser().parsebytes(wheel.read(metadata + "/METADATA"))
        tags = BytesParser().parsebytes(wheel.read(metadata + "/WHEEL"))
        if (info.get_all("Name") != ["elesim-" + role] or info.get_all("Version") != [VERSION]
                or tags.get_all("Wheel-Version") != ["1.0"] or tags.get_all("Tag") != ["py3-none-any"]
                or (role != "protocol" and f"elesim-protocol=={VERSION}" not in info.get_all("Requires-Dist", []))):
            raise ValueError(f"{role}: wheel metadata mismatch")
        if _identity(files) != _WHEELS[role]:
            raise ValueError(f"{role}: unrecognized wheel contents")


def _check_package(root: Path, source: Path) -> str:
    files = _inventory(root, (".",))
    files.pop("manifest.json")
    record = _record(root / "manifest.json")
    if (record != dict(format=1, revision=REVISION, dirty=False, files=files)
            or record["dirty"] is not False or type(record["format"]) is not int):
        raise ValueError("demo manifest, revision or file inventory mismatch")
    if _identity({k:v for k, v in files.items() if not k.endswith(".whl")}) != _PACKAGE:
        raise ValueError("demo configuration, assets or installer changed")
    expected = set()
    protocol = set()
    for role in ROLES:
        for name in (role, "protocol"):
            relative = f"roles/{role}/wheels/elesim_{name}-{VERSION}-py3-none-any.whl"
            expected.add(relative)
            _check_wheel(root / relative, source, name)
            if name == "protocol":
                protocol.add(files[relative])
    if expected != {k for k in files if k.endswith(".whl")} or len(protocol) != 1:
        raise ValueError("expected four role wheels sharing one protocol wheel")
    return _identity(record)[:20]


def _calibrated_path(source: Path):
    """Reconstruct calibrated sample 332 without loading any application or device code."""
    import numpy as np

    root = source / "payload/data/policies/hug-d100"
    raw = (root / "manifest.json").read_bytes()
    model = json.loads(raw)
    calibration = _project(source, "pilot") / "elesim_pilot/reconstruction/robot_d100.json"
    servo = json.loads(calibration.read_bytes())
    if servo["model"] != hashlib.sha256(raw).hexdigest() or model["dt_s"] != .01:
        raise ValueError("D100 servo model mismatch")
    row, = [r for r in json.loads((root / "capture.json").read_bytes()) if r["point"] == 332]
    with np.load(root / "anchors.npz", allow_pickle=False) as anchors:
        q = np.tensordot(row["weights"], anchors["commands"], axes=1)
    q = np.concatenate((q, np.repeat(q[-1:], 2001 - len(q), axis=0)))
    q = np.clip(q, model["lower"], model["upper"]).astype("<f4").astype(float)
    excess = np.maximum(0., -.56 - q[:, 2] - .5 * q[:, 3])
    q[:, 2] += .5 * excess
    q[:, 3] += excess
    if hashlib.sha256(q.astype("<f4").tobytes()).hexdigest() != servo["profiles"]["332"]["sha256"]:
        raise ValueError("D100 calibrated sample 332 mismatch")
    # The exhibition release lifts only after closing and stands upright on return.
    upright = np.deg2rad(-87.)
    q[480:, 1] = np.interp(np.arange(480, 2001), [480, 608, 790, 995],
                           [q[480, 1], upright, upright, q[-1, 1]])
    q = q.astype("<f4")
    if (q.shape != (2001, 4) or not np.isfinite(q).all() or not np.all(q[1469:] == q[-1])
            or np.any(np.abs(np.diff(q, axis=0)) > np.asarray(model["max_step"]) + 1e-7)
            or hashlib.sha256(q.tobytes()).hexdigest() != _FORWARD
            or hashlib.sha256(q[::-1].tobytes()).hexdigest() != _RETURN):
        raise ValueError("D100 Pilot forward or reverse trajectory mismatch")
    return q


def _d100(source: Path) -> dict:
    sim = _project(source, "sim") / "elesim_sim/demo_d100.f32"
    if sim.read_bytes() != _calibrated_path(source).tobytes():
        raise ValueError("D100 Pilot/Sim trajectory mismatch")
    return dict(point=332, outbound=2001, reverse=2001, return_playback=1469,
                forward_sha256=_FORWARD, reverse_sha256=_RETURN)


def verify(source: Path, *, revision: str, profile: str, package: Path | None = None) -> dict:
    if profile != PROFILE or revision != REVISION:
        raise ValueError("unsupported demo profile or revision")
    inputs = ("payload", "installer/demo", "installer/__init__.py", "demo", "demo.example.yaml",
              "README.md", "docs/demo-deployment.md")
    if _identity(_inventory(source.absolute(), inputs)) != _SOURCE:
        raise ValueError("demo source does not match the reviewed revision")
    result = dict(profile=profile, revision=revision, version=VERSION, d100=_d100(source),
                  scoped_activation=False, package_id=None)
    if package is not None:
        result["package_id"] = _check_package(package.absolute(), source)
    return result


def _isolated(path: Path, source: Path, package: Path) -> None:
    if not path.is_absolute() or ".." in path.parts or any(c in str(path) for c in "\r\n"):
        raise ValueError("a clean absolute demo path is required")
    _reject_symlinked_ancestors(path)
    if any(path.is_relative_to(p.resolve()) for p in (source, package)):
        raise ValueError("demo plan paths must be outside the source and package")
    # An absent child of a live installation is still inside its ownership boundary.
    markers = ("install-state.json", "install-ownership.json", "owner.json", ".git/HEAD")
    if any((root / ".git").is_file() or any(os.path.lexists(root / m) for m in markers)
           for root in path.parents):
        raise ValueError("demo plan path overlaps an existing installation or checkout")


def _site(path: Path) -> tuple[dict, str]:
    import yaml

    class UniqueLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            result = super().construct_mapping(node, deep)
            if len(result) != len(node.value):
                raise ValueError("duplicate site setting")
            return result

    with _open_regular_file(path) as stream:
        st = os.fstat(stream.fileno())
        if st.st_uid != os.getuid() or st.st_mode & 0o077 or st.st_size > 65536:
            raise ValueError("use a private local site file")
        raw = stream.read()
    try:
        site = yaml.load(raw, Loader=UniqueLoader)
    except yaml.YAMLError:
        raise ValueError("invalid demo site YAML") from None
    fields = {"network", "hosts", "scenario", "sim_gpu", "security", "desktop_install"}
    if (not isinstance(site, dict) or set(site) - fields or site.get("scenario") != "cylinder_100"
            or site.get("security") not in ("sros2", "trusted-network")
            or site.get("network") not in ("lan", "tailscale")
            or type(site.get("sim_gpu")) is not int or site["sim_gpu"] < 0):
        raise ValueError("specify the Sim-only scenario, network, security and GPU without Robot settings")
    hosts = site.get("hosts")
    if (not isinstance(hosts, dict) or set(hosts) != set(ROLES)
            or not all(isinstance(v, str) for v in hosts.values())
            or hosts["pilot"] != hosts["sim"] or hosts["ui"] == hosts["sim"]):
        raise ValueError("expected a UI host and a separate Pilot/Sim host")
    ranges = ("100.64.0.0/10",) if site["network"] == "tailscale" else (
        "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    try:
        if any(not any(IPv4Address(v) in IPv4Network(n) for n in ranges) for v in hosts.values()):
            raise ValueError
    except ValueError:
        raise ValueError("invalid private demo network addresses") from None
    desktop = site.get("desktop_install")
    if "desktop_install" in site and (not isinstance(desktop, str) or not Path(desktop).is_absolute()
                                        or ".." in Path(desktop).parts or "\n" in desktop):
        raise ValueError("invalid Desktop sidecar installation reference")
    return site, hashlib.sha256(raw).hexdigest()


def plan(source: Path, *, profile: str, revision: str, package: Path, host: str,
         prefix: Path, config: Path) -> dict:
    """Describe the standalone Sim-only adapter. Never create, activate or adopt an installation."""
    if host not in _HOSTS or not package or not prefix or not config:
        raise ValueError("planning requires a package, isolated prefix, private config and host")
    for path in (prefix, config):
        _isolated(path, source, package)
    if os.path.lexists(prefix) or not prefix.parent.is_dir():
        raise ValueError("demo prefix must be a new child of an existing directory")
    site, site_hash = _site(config)
    if site.get("desktop_install") and Path(site["desktop_install"]).resolve() == prefix:
        raise ValueError("an existing network installation cannot be the candidate prefix")
    result = verify(source, revision=revision, profile=profile, package=package)
    roles = _HOSTS[host]
    command = [str(prefix / "demo"), "--prefix", str(prefix), "--config", str(config)]
    security = {"profile": site["security"]}
    if site["security"] == "sros2":
        security["enclaves"] = {role: f"/elesim_demo/{role}" for role in roles}
        security["required"] = ["assigned role keystores", "domain 44 and Sim-only topics", "Enforce allow/deny"]
    else:
        security["required"] = ["operator-confirmed controlled network"]
    return dict(result, adapter_version=1, operation="plan", host=host, prefix=str(prefix),
                config_sha256=site_hash, roles=list(roles), system_id="elesim_demo_sim", domain=44,
                network=site["network"], security=security, sim_gpu=site["sim_gpu"],
                entries={role:_ENTRIES[role] for role in roles}, native_robot=False,
                environment={"ELESIM_DEMO_SIM_ONLY":"1", "ELESIM_DEMO_TRIAL":"0"},
                commands={"check":[*command, "check", *roles], "up":[*command, "up", "--sim-only", *roles],
                          "down":[*command, "down", *roles]},
                required_state=["fresh standalone owner and pinned Docker Engine",
                                "current bundle and installed role image IDs match the verified package",
                                "both hosts checked before starting compute then UI"],
                required_host_proof=["domain 44 unused", "DDS binding and peer match without Robot",
                                     "private role credentials or confirmed trusted network",
                                     "available Sim GPU and UI display", "two decoded streams",
                                     "Sim-only D100 contact, release and return"],
                host_verified=False)


def _matches(value, pattern: str) -> bool:
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def _docker(*args: str) -> str:
    env = dict(os.environ)
    for name in ("DOCKER_CONTEXT", "DOCKER_HOST"):
        env.pop(name, None)
    try:
        return subprocess.run(["docker", *args], env=env, text=True, capture_output=True,
                              check=True, timeout=15, stdin=subprocess.DEVNULL).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        raise ValueError("local Docker inspection failed") from None


def _image(socket: str, ref: str, expected_id: str, labels: dict) -> tuple[list, dict]:
    items = json.loads(_docker("--host", socket, "image", "inspect", ref))
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        raise ValueError("expected one local Docker image")
    item = items[0]
    if item.get("Id") != expected_id:
        raise ValueError("Docker image ID differs from the local pin")
    config, rootfs = item.get("Config"), item.get("RootFS")
    if not isinstance(config, dict) or not isinstance(rootfs, dict):
        raise ValueError("missing Docker image metadata")
    actual, layers = config.get("Labels"), rootfs.get("Layers")
    if not isinstance(actual, dict) or any(actual.get(k) != v for k, v in labels.items()):
        raise ValueError("Docker ownership or fingerprint mismatch")
    if not isinstance(layers, list) or not layers or not all(_matches(v, "sha256:[0-9a-f]{64}") for v in layers):
        raise ValueError("invalid Docker image layers")
    return layers, config


def _image_proof(engine: dict, owner: str, key: str, pins: dict) -> dict:
    if (not isinstance(engine, dict) or set(engine) != {"context", "id"}
            or not _matches(engine["context"], "[A-Za-z0-9_][A-Za-z0-9_.-]*")
            or not _matches(engine["id"], "[A-Za-z0-9:-]+")
            or _docker("context", "show") != engine["context"]):
        raise ValueError("Docker context differs from the standalone owner")
    # Resolve the context without contacting its daemon. Pin all subsequent reads to that local socket.
    socket = _docker("context", "inspect", engine["context"], "--format", "{{.Endpoints.docker.Host}}")
    if not _matches(socket, r"unix:///[A-Za-z0-9_./-]+"):
        raise ValueError("demo verification requires a local Unix Docker socket")
    def check_engine():
        if _docker("--host", socket, "info", "--format", "{{.ID}}") != engine["id"]:
            raise ValueError("Docker Engine differs from the standalone owner")
    check_engine()
    images = {}
    for role, pin in pins.items():
        project = f"elesim-demo-{owner[:12]}-{role}"
        ref = f"{project}:{key}"
        if (not isinstance(pin, dict) or set(pin) != {"ref", "id", "base_id", "base_fingerprint"}
                or pin["ref"] != ref or not _matches(pin["base_fingerprint"], "[0-9a-f]{64}")
                or not all(_matches(pin[k], "sha256:[0-9a-f]{64}") for k in ("id", "base_id"))):
            raise ValueError(f"{role}: expected a direct local installation image pin")
        base, base_config = _image(socket, pin["base_id"], pin["base_id"], {
            "io.elesim.build_fingerprint": pin["base_fingerprint"], "com.docker.compose.service": role,
        })
        base_owner = base_config["Labels"].get("io.elesim.install_uuid")
        if not isinstance(base_owner, str) or str(UUID(base_owner)) != base_owner:
            raise ValueError("missing managed base image owner")
        layers, config = _image(socket, ref, pin["id"], {
            "io.elesim.demo.owner": owner, "io.elesim.demo.release": key, "io.elesim.demo.role": role,
            "io.elesim.install_uuid": owner, "io.elesim.build_fingerprint": key,
            "com.docker.compose.project": project, "com.docker.compose.service": role,
        })
        if (len(layers) <= len(base) or layers[:len(base)] != base
                or config.get("Entrypoint") != ["/usr/local/bin/elesim-demo"] or config.get("Cmd") not in (None, [])):
            raise ValueError(f"{role}: Docker base layers or demo entrypoint changed")
        images[role] = pin["id"]
    check_engine()
    return images


def _review(source, profile, revision, package, proof_id):
    if not package or not _matches(proof_id, "[0-9a-f]{32}"):
        raise ValueError("specify a review package and a shared 32-hex proof ID")
    result = verify(source, profile=profile, revision=revision, package=package)
    return dict(result, proof_id=proof_id, adapter_version=1, system_id="elesim_demo_sim",
                domain=44, native_robot=False, runtime_verified=False)


def installed(source: Path, *, profile: str, revision: str, package: Path, host: str, prefix: Path,
              config: Path, owner: str, proof_id: str) -> dict:
    """Check a standalone selection under its existing advisory lock. Never initialize or repair it."""
    import fcntl

    if (host not in _HOSTS or not prefix or not config or not package or not _matches(owner, "[0-9a-f]{32}")):
        raise ValueError("specify the standalone host, prefix, config, package and expected owner")
    for path in (prefix, config):
        _isolated(path, source, package)
    if (not prefix.is_dir() or prefix.stat().st_uid != os.geteuid()
            or any(os.path.lexists(prefix / m) for m in ("install-state.json", "install-ownership.json", ".git"))
            or any(p.resolve().is_relative_to(prefix) for p in (source, package, config))):
        raise ValueError("expected an isolated standalone installation")
    site, config_hash = _site(config)
    if site.get("desktop_install") and Path(site["desktop_install"]).resolve() == prefix:
        raise ValueError("the standalone prefix cannot be its own sidecar installation")
    review = _review(source, profile, revision, package, proof_id)
    key = review["package_id"]
    roles = _HOSTS[host]
    with _open_regular_file(prefix / ".operation.lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        info = _record(prefix / "owner.json")
        if (type(info.get("format")) is not int or info["format"] != 1 or info.get("prefix") != str(prefix)
                or type(info.get("uid")) is not int or info["uid"] != os.geteuid() or info.get("owner") != owner):
            raise ValueError("standalone owner, account or prefix mismatch")
        if (os.readlink(prefix / "current") != f"versions/{key}"
                or os.readlink(prefix / "demo") != "current/bundle/demo"):
            raise ValueError("current selection or launcher differs from the reviewed package")
        version = prefix / "versions" / key
        state = _record(version / "installed.json")
        if (set(state) != {"owner", "release", "roles", "images"} or state["owner"] != owner
                or state["release"] != key or not isinstance(state["roles"], list)
                or not all(isinstance(r, str) for r in state["roles"]) or sorted(state["roles"]) != sorted(roles)
                or not isinstance(state["images"], dict) or set(state["images"]) != set(roles)):
            raise ValueError("expected exactly the assigned standalone roles and release")
        bundle = version / "bundle"
        if (_check_package(bundle, source) != key or _record(bundle / "manifest.json") != _record(package / "manifest.json")
                or not os.access(bundle / "demo", os.X_OK)):
            raise ValueError("installed bundle differs from the reviewed package or cannot launch")
        images = _image_proof(info["engine"], owner, key, state["images"])
    # desktop_install is local and hosts.robot is excluded from the Sim-only graph.
    peers = {r: site["hosts"][r] for r in _ENTRIES}
    receipt = dict(review, operation="installed", host=host, owner=owner, images=images,
                   engine_sha256=_identity({"id": info["engine"]["id"]}), config_sha256=config_hash,
                   peers_sha256=_identity(peers), network=site["network"], security=site["security"],
                   sim_gpu=site["sim_gpu"])
    return dict(receipt, receipt_sha256=_identity(receipt))


def compare(source: Path, *, profile: str, revision: str, package: Path, proof_id: str,
            ui: Path, compute: Path) -> dict:
    """Compare trusted operator captures from one review. These are not signed attestations."""
    review = _review(source, profile, revision, package, proof_id)
    common = ("peers_sha256", "network", "security", "sim_gpu")
    receipts = []
    for host, path in (("ui", ui), ("compute", compute)):
        record = _record(path)
        digest = record.pop("receipt_sha256", None)
        fixed = dict(review, operation="installed", host=host)
        if (digest != _identity(record)
                or set(record) != set(fixed) | set(common) | {"owner", "images", "engine_sha256", "config_sha256"}
                or _identity({k:record[k] for k in fixed}) != _identity(fixed)
                or not _matches(record["owner"], "[0-9a-f]{32}")
                or not all(_matches(record[k], "[0-9a-f]{64}") for k in ("engine_sha256", "config_sha256", "peers_sha256"))
                or record["network"] not in ("lan", "tailscale") or record["security"] not in ("sros2", "trusted-network")
                or type(record["sim_gpu"]) is not int or record["sim_gpu"] < 0
                or not isinstance(record["images"], dict) or set(record["images"]) != set(_HOSTS[host])
                or not all(_matches(v, "sha256:[0-9a-f]{64}") for v in record["images"].values())):
            raise ValueError(f"invalid {host} installed receipt for this review")
        receipts.append(record)
    left, right = receipts
    if (any(left[k] != right[k] for k in common) or left["owner"] == right["owner"]
            or left["engine_sha256"] == right["engine_sha256"]
            or len(set(left["images"].values()) | set(right["images"].values())) != len(_ENTRIES)):
        raise ValueError("expected separate installations and matching Sim-only deployment settings")
    return dict(review, operation="compare", compatible=True, images={**left["images"], **right["images"]},
                **{k:left[k] for k in common})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--profile", required=True, choices=[PROFILE])
    parser.add_argument("--package", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true")
    action.add_argument("--installed", action="store_true")
    action.add_argument("--compare", type=Path, nargs=2, metavar=("UI_JSON", "COMPUTE_JSON"))
    parser.add_argument("--owner")
    parser.add_argument("--proof-id")
    parser.add_argument("--host", choices=sorted(_HOSTS))
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    try:
        inputs = dict(source=args.source, revision=args.revision, profile=args.profile, package=args.package)
        if args.owner and not args.installed or args.proof_id and not (args.installed or args.compare):
            parser.error("--owner requires --installed and --proof-id requires --installed or --compare")
        if args.plan or args.installed:
            inputs.update(host=args.host, prefix=args.prefix, config=args.config)
            result = (installed(**inputs, owner=args.owner, proof_id=args.proof_id)
                      if args.installed else plan(**inputs))
        else:
            if args.host or args.prefix or args.config:
                parser.error("--host, --prefix and --config require --plan or --installed")
            result = (compare(**inputs, ui=args.compare[0], compute=args.compare[1], proof_id=args.proof_id)
                      if args.compare else verify(**inputs))
        print(json.dumps(result, sort_keys=True))
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Demo verification failed: {str(exc)[:180]}\n")


if __name__ == "__main__":
    main()
