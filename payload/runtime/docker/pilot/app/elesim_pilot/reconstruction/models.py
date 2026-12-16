"""Load explicit trusted model factories, validating API and checkpoint hashes."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
import hashlib
import importlib
import json
from pathlib import Path
import re

import yaml

from .contracts import MODEL_API_VERSION


METHODS = {"segmenter": "segment", "pose": "estimate", "pose_correction": "correct",
           "completion": "complete", "mesher": "mesh", "planner": "plan"}
_FACTORY = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*\Z")


@dataclass(frozen=True)
class Model:
    stage: str
    implementation: object
    provenance: dict


def _identity(handle):
    s = os.fstat(handle.fileno())
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _digest(handle):
    digest = hashlib.sha256()
    while part := handle.read(1024*1024):
        digest.update(part)
    return digest.hexdigest()


@lru_cache(maxsize=32)
def _readonly_digest(path, identity):
    with path.open("rb") as handle:
        if _identity(handle) != identity:
            raise ValueError("asset changed before verification")
        digest = _digest(handle)
        if _identity(handle) != identity:
            raise ValueError("asset changed during verification")
        return digest


def load_model(stage, spec, root: Path) -> Model:
    if stage not in METHODS or not isinstance(spec, dict) or set(spec) - {"factory", "options", "assets"}:
        raise ValueError(f"invalid {stage} model configuration")
    factory = spec.get("factory", "")
    if not isinstance(factory, str) or not _FACTORY.fullmatch(factory):
        raise ValueError(f"{stage} factory must be module:callable")
    options = spec.get("options", {})
    assets = spec.get("assets", {})
    if not isinstance(options, dict) or not isinstance(assets, dict) or len(assets) > 16:
        raise ValueError("model options/assets must be bounded objects")
    if len(json.dumps(options, allow_nan=False)) > 32768:
        raise ValueError("model options exceed budget")
    paths, hashes = {}, {}
    for name, asset in assets.items():
        if not isinstance(name, str) or not name.isidentifier() or not isinstance(asset, dict) or set(asset) != {"path", "sha256"}:
            raise ValueError("model assets require a name, path and sha256")
        path = Path(asset["path"]).expanduser()
        path = path if path.is_absolute() else root / path
        if not path.is_file():
            raise ValueError(f"missing {stage} model asset: {path}")
        path = path.resolve()
        with path.open("rb") as handle:
            identity = _identity(handle)
            if os.fstatvfs(handle.fileno()).f_flag & os.ST_RDONLY:
                digest = _readonly_digest(path, identity)
            else:
                digest = _digest(handle)
            if _identity(handle) != identity:
                raise ValueError("asset changed during verification")
        if digest != asset["sha256"]:
            raise ValueError(f"{stage} asset hash mismatch: {name}")
        paths[name], hashes[name] = str(path), digest
    module, name = factory.split(":")
    try:
        constructor = getattr(importlib.import_module(module), name)
        kwargs = dict(options=dict(options), assets=dict(paths))
        if getattr(constructor, "accepts_verified_asset_hashes", False):
            kwargs["verified_asset_hashes"] = dict(hashes)
        implementation = constructor(**kwargs)
    except Exception as exc:
        raise RuntimeError(f"{stage} model factory {factory} could not load: {exc}") from exc
    api_version = getattr(implementation, "api_version", None)
    if type(api_version) is not int or api_version != MODEL_API_VERSION:
        raise ValueError(f"{stage} model API version must be {MODEL_API_VERSION}")
    if getattr(implementation, "stage", None) != stage or not callable(getattr(implementation, METHODS[stage], None)):
        raise ValueError(f"{stage} model does not implement {METHODS[stage]}")
    version = getattr(implementation, "version", None)
    if not isinstance(version, str) or not 1 <= len(version) <= 128:
        raise ValueError(f"{stage} model must report a bounded version")
    return Model(stage, implementation, {"factory": factory, "version": version, "assets": hashes,
        "options_sha256": hashlib.sha256(json.dumps(options, sort_keys=True, allow_nan=False).encode()).hexdigest()})


def load_models(path, *, general_object=False):
    path = Path(path).expanduser().resolve()
    if path.stat().st_size > 128*1024:
        raise ValueError("pipeline configuration exceeds budget")
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or set(config) != {"schema_version", "models"} or type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("pipeline configuration requires schema_version 1 and models")
    specs = config["models"]
    if not isinstance(specs, dict) or set(specs) - {*METHODS, "pose_corrections"}:
        raise ValueError("unknown reconstruction model stage")
    if "pose_correction" in specs:
        raise ValueError("use the ordered pose_corrections list")
    if not {"segmenter", "pose", "completion", "mesher"} <= set(specs):
        raise ValueError("segmenter, pose, completion and mesher models are required")
    corrections = specs.get("pose_corrections", [])
    if not isinstance(corrections, list) or len(corrections) > 4:
        raise ValueError("pose_corrections must be an ordered list of at most four models")
    if general_object:
        specs = {stage: specs[stage] for stage in ('pose','completion','mesher')}
        specs['segmenter'] = {'factory':'elesim_pilot.reconstruction.foreground:FlatFloorForeground'}
        corrections = []
    models = {stage: load_model(stage, spec, path.parent)
              for stage, spec in specs.items() if stage != "pose_corrections"}
    return models, tuple(load_model("pose_correction", spec, path.parent) for spec in corrections)
