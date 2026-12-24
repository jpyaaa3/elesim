"""Offline, host-local copies of a verified demo. No credentials or Docker tags."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile

from . import native
from .artifact import check_package, copy_item, identity, inventory
from .engine import Engine, OWNER, ROLE, RELEASE, assert_labels, invoke
from .ownership import read_record, write_record
from .site import ROLES, Site


def _plain(path):
    if path.is_symlink() or path.resolve() != path or not path.is_dir():
        raise ValueError(f"Expected a non-linked directory: {path}")
    return path


def _image_metadata(path):
    """Refuse a docker-save archive that could replace unrelated image tags."""
    with tarfile.open(path, mode="r:") as archive:
        seen = set()
        for entry in archive:
            name = Path(entry.name)
            if (name.is_absolute() or ".." in name.parts or not (entry.isdir() or entry.isfile())
                    or name in seen):
                raise ValueError(f"Unexpected image archive entry {entry.name}")
            seen.add(name)

        def read(name):
            member = archive.getmember(name)
            if not member.isfile() or member.size > 32 * 1024 * 1024:
                raise ValueError("Invalid Docker metadata")
            return archive.extractfile(member).read()

        if Path("repositories") in seen and json.loads(read("repositories")):
            raise ValueError("Cannot restore named Docker repositories")
        if Path("index.json") in seen:
            for item in json.loads(read("index.json"))["manifests"]:
                annotations = item.get("annotations", {})
                if any(k in annotations for k in ("io.containerd.image.name", "org.opencontainers.image.ref.name")):
                    raise ValueError("Cannot restore tagged OCI archive")
        records = json.loads(read("manifest.json"))
        if len(records) != 1 or records[0].get("RepoTags"):
            raise ValueError("Expected one untagged role image")
        raw = read(records[0]["Config"])
        config = json.loads(raw)
        if not config["rootfs"]["diff_ids"] or len(config["rootfs"]["diff_ids"]) != len(records[0]["Layers"]):
            raise ValueError("Unexpected image layer count")
        return {"config": "sha256:" + sha256(raw).hexdigest(), "layers": config["rootfs"]["diff_ids"],
                "labels": config["config"]["Labels"]}


def _provenance(role, key, owner):
    if not re.fullmatch("[0-9a-f]{32}", owner):
        raise ValueError("Invalid source ownership")
    return {OWNER: owner, ROLE: role, RELEASE: key}


def _match_image(meta, origin):
    if any(meta["labels"].get(k) != v for k, v in origin.items()):
        raise ValueError("Frozen image provenance mismatch")


def freeze(inst, state, dest, site_path):
    dest = dest.expanduser().absolute()
    if (dest.resolve() != dest or dest.is_relative_to(inst.root)
            or any((p/".git").is_file() or (p/".git/HEAD").is_file()
                   for p in (dest, *dest.parents))):
        raise ValueError("Keep the private backup outside installations and Git")
    key = state["release"]
    bundle = inst.path(key)/"bundle"
    if check_package(bundle) != key:
        raise ValueError("Unverified release")
    if read_record(bundle/"manifest.json")["dirty"]:
        raise ValueError("Freeze only a package built from a clean demo revision")
    Site.load(site_path)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    copy_item(bundle, dest/"bundle")
    copy_item(site_path, dest/"site.yaml")
    (dest/"site.yaml").chmod(0o600)
    info = dict(format=1, release=key, roles=state["roles"], images={})
    if state["images"]:
        engine = Engine(inst)
        (dest/"images").mkdir(mode=0o700)
        for role, pin in state["images"].items():
            engine.verified_image(role, key, pin)
            archive = dest/"images"/f"{role}.tar"
            print(f"Saving {role} {pin['id']}", flush=True)
            invoke([*engine.docker, "image", "save", "-o", archive, pin["id"]])
            archive.chmod(0o600)
            meta = _image_metadata(archive)
            owner = pin.get("origin", inst.owner)
            _match_image(meta, _provenance(role, key, owner))
            info["images"][role] = dict(id=pin["id"], origin=owner, config=meta["config"],
                                        base_id=pin["base_id"], base_fingerprint=pin["base_fingerprint"])
    if "robot" in state["roles"]:
        native.verify(inst, state)
        src = inst.root/"native"/state["native"]
        native.copy_runtime(src, dest/"robot", archive=True)
        info.update(native=state["native"], native_digest=state["native_digest"])
    info["files"] = inventory(dest)
    write_record(dest/"backup.json", info)
    return identity(info)


def verify(folder, expected):
    folder = _plain(folder.expanduser().absolute())
    data = read_record(folder/"backup.json")
    if data.get("format") != 1 or identity(data) != expected:
        raise ValueError("Backup fingerprint mismatch")
    if inventory(folder, exclude=("backup.json",)) != data["files"]:
        raise ValueError("Missing, extra or modified backup files")
    roles = data["roles"]
    key = check_package(folder/"bundle")
    if (not roles or not set(roles) <= set(ROLES) or len(set(roles)) != len(roles)
            or set(data["images"]) != set(roles)-{"robot"} or data["release"] != key
            or read_record(folder/"bundle/manifest.json")["dirty"]):
        raise ValueError("Backup release or roles changed")
    Site.load(folder/"site.yaml")
    for role, pin in data["images"].items():
        meta = _image_metadata(folder/"images"/f"{role}.tar")
        _match_image(meta, _provenance(role, key, pin["origin"]))
        if (meta["config"] != pin["config"] or not re.fullmatch("sha256:[0-9a-f]{64}", pin["id"])):
            raise ValueError("Backup image changed")
    if "robot" in roles:
        if (data["native"] != native.native_id(folder/"bundle/roles/robot")
                or native.fingerprint(folder/"robot", archive=True) != data["native_digest"]):
            raise ValueError("Native backup changed")
    return data


def _restore_image(engine, role, key, archive, pin):
    # Docker Desktop can identify an image by the OCI index, a classic
    # daemon by the config. Check both forms against the verified archive.
    meta = _image_metadata(archive)
    origin = _provenance(role, key, pin["origin"])
    _match_image(meta, origin)
    tag = f"{engine.installation.project}-{role}:{key}"
    if engine.inspect("image", tag, optional=True) is not None:
        raise ValueError(f"Refusing to overwrite existing Docker tag {tag}")
    # Exercise the actual untagged export even if a previous deployment is
    # cached. A tag alias alone is insufficient evidence of recoverability.
    print(f"Loading {role} from local archive", flush=True)
    result = invoke([*engine.docker, "image", "load", "-i", archive], capture=True)
    loaded = re.findall(r"^Loaded image ID: (sha256:[0-9a-f]{64})$", result.stdout, re.M)
    if len(loaded) > 1:
        raise ValueError("Ambiguous restored image ID")
    image = engine.inspect("image", loaded[0] if loaded else pin["id"])
    assert_labels(image, origin)
    if (image["RootFS"]["Layers"] != meta["layers"]
            or image["Config"]["Labels"] != meta["labels"]):
        raise ValueError("Loaded image differs from the backup")
    if image["Id"] not in (pin["id"], meta["config"]):
        # A different engine can synthesize a new manifest digest. Verify its
        # entire config before giving the restored copy an installation tag.
        import tempfile
        with tempfile.TemporaryDirectory(dir=engine.installation.root) as temp:
            saved = Path(temp)/"image.tar"
            invoke([*engine.docker, "image", "save", "-o", saved, image["Id"]])
            if _image_metadata(saved)["config"] != pin["config"]:
                raise ValueError("Imported role has different image configuration")
    invoke([*engine.docker, "image", "tag", image["Id"], tag])
    record = dict(ref=tag, id=image["Id"], origin=pin["origin"], base_id=pin["base_id"],
                  base_fingerprint=pin["base_fingerprint"])
    engine.verified_image(role, key, record)
    return record


def sources(archives, selection):
    locations = {}
    for path, fingerprint in archives:
        folder = Path(path).expanduser().absolute()
        data = verify(folder, fingerprint)
        if locations and data["release"] != next(iter(locations.values()))[1]["release"]:
            raise ValueError("Cannot mix demo revisions")
        for role in data["roles"]:
            if selection and role not in selection:
                continue
            if role in locations:
                raise ValueError(f"Ambiguous source for {role}")
            locations[role] = (folder, data)
    if not locations or (selection and set(selection) != set(locations)):
        raise ValueError("Missing offline role backup")
    return locations


def restore(inst, locations, config=None):
    folder, info = next(iter(locations.values()))
    key = info["release"]
    target = inst.path(key)
    if target.exists() or target.resolve() != target:
        raise ValueError("Use a new prefix or select the existing release")
    site = inst.root/"site.yaml"
    if site.is_symlink():
        raise ValueError("Refusing linked site configuration")
    source = config or folder/"site.yaml"
    if site.exists() and config:
        raise ValueError("Existing site.yaml kept. Omit --config or use a new prefix")
    Site.load(site if site.exists() else source)
    target.mkdir(mode=0o700, parents=True)
    copy_item(folder/"bundle", target/"bundle")
    if check_package(target/"bundle") != key:
        raise ValueError("Release changed during restore")
    state = dict(owner=inst.owner, release=key, roles=list(locations), images={})
    if "robot" in locations:
        home, robot = locations["robot"]
        native.restore(inst, home/"robot", robot)
        state.update(native=robot["native"], native_digest=robot["native_digest"])
    if set(locations)-{"robot"}:
        engine = Engine(inst, create=True)
        for role, (home, data) in locations.items():
            if role != "robot":
                state["images"][role] = _restore_image(engine, role, key,
                    home/"images"/f"{role}.tar", data["images"][role])
    if not site.exists():
        copy_item(source, site)
        site.chmod(0o600)
    write_record(target/"installed.json", state)
    inst.activate(key)
    return key
