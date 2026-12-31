"""Run the practice matrix only, from the project root.

Use OUTPUT all for a fresh run, or OUTPUT capture, then OUTPUT replay and
OUTPUT score with --resume and the same selection. --captures PATH/practice
reuses an existing sensor set read-only. Failed subprocess staging directories
remain available for inspection. No qualification layout can be selected.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import cv2
import numpy as np
import scipy

from elesim_pilot.slam.geometry import Wrist
from workbench.research.analysis import slam_qualification_verify as verify
from workbench.research.analysis.slam_qualification import score_case
from .qualification_replay import LIDAR_VOXELS, MODES


RULES = Path("workbench/evidence/curated/planning/slam_goal/qualification_v1.json")
_CASES = tuple(f"S{i:02}" for i in range(1, 11))
_ARM = Path("payload/data/models/arm/default.json")
_EYE = Path("payload/data/calibration/cameras/zed_mini.hand_eye.json")
_PROJECTS = {"elesim_pilot": Path("payload/runtime/docker/pilot/app"),
             "elesim_protocol": Path("payload/runtime/common/protocol"),
             "workbench": Path(".")}
_THREADS = dict(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                PYTHONDONTWRITEBYTECODE="1")


def _origins():
    """The interpreter must use the checkout we fingerprint, not installed copies."""
    paths = {}
    for name in ("elesim_pilot", "elesim_pilot.slam.tracker", Wrist.__module__,
                 "elesim_protocol", verify.EnvironmentArtifact.__module__, verify.__name__,
                 "workbench.research.analysis.slam_qualification", __package__ + ".qualification_replay",
                 __spec__.name):
        parts = name.split(".")
        expected = _PROJECTS[parts[0]].joinpath(*parts)
        expected = expected / "__init__.py" if expected.is_dir() else expected.with_suffix(".py")
        module = sys.modules[__name__ if name == __spec__.name else name]
        actual = Path(module.__file__).resolve()
        if actual != expected.absolute():
            raise ValueError(f"wrong import origin for {name}: {actual}")
        paths[name] = str(actual)
    return paths


def _source():
    """Record actual staged source bytes, including files outside Git's index."""
    files = {_ARM, _EYE, RULES}
    for name in ("elesim_pilot", "elesim_protocol"):
        files.update((_PROJECTS[name] / name).rglob("*.py"))
    for folder, names in (
        ("analysis", ("slam_score", "slam_genesis_texture", "slam_qualification",
                      "slam_qualification_verify", "slam_qualification_surfaces", "slam_qualification_texture")),
        ("experiments/slam", ("qualification_matrix", "qualification_rooms", "qualification_capture",
                              "qualification_replay", "room", "perturb_rooms")),
    ):
        files.update(Path("workbench/research", folder, name+".py") for name in names)
    files.update(f for parent in ("workbench", "workbench/research", "workbench/research/analysis",
                                 "workbench/research/experiments", "workbench/research/experiments/slam")
                 if (f := Path(parent, "__init__.py")).is_file())
    return {str(f): verify._digest(f) for f in sorted(files)}


def _selection(items, choices):
    values = tuple(choices if items is None else items)
    if not values or len(set(values)) != len(values) or not set(values) <= set(choices):
        raise ValueError("empty, duplicate or unknown matrix selection")
    return list(values)


def _pin(path, value):
    if path.exists() or path.is_symlink():
        if verify._json(path) != value:
            raise ValueError(f"changed practice inputs or evidence at {path}")
        return
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


@contextmanager
def _locked(root, resume, plan, *, check_frozen=None, read_only=False):
    if root.is_symlink() or any(p.is_symlink() for p in root.parents):
        raise ValueError("unsafe output path")
    if not (resume or read_only):
        root.mkdir(parents=True, exist_ok=False)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "matrix.json"
        if (root / "source-changed").exists():
            raise ValueError("source changed during practice, use a new output directory")
        if resume and not manifest.is_file():
            raise ValueError("refusing to adopt an unrecognized output directory")
        if read_only:
            if verify._json(manifest) != plan:
                raise ValueError("changed verification manifest")
        else:
            _pin(manifest, plan)
        checked = False

        def check_sources():
            nonlocal checked
            checked = True
            # Even capture-only, replay-only and interrupted runs must not
            # contribute cells under a stale source fingerprint on resume.
            try:
                if check_frozen is not None:
                    check_frozen()
                if plan["files"] != _source() or plan["origins"] != _origins():
                    raise ValueError("source changed during practice")
            except Exception:
                if not read_only:
                    (root / "source-changed").touch(exist_ok=False)
                raise

        try:
            yield check_sources
        finally:
            if not checked:
                check_sources()
    finally:
        os.close(fd)


def _publish(path, build):
    """Only completed attempts enter the canonical directory tree."""
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("symlink in practice output")
    if path.exists():
        if not path.is_dir():
            raise FileExistsError(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = Path(mkdtemp(prefix=f".unfinished-{path.name}-", dir=path.parent))
    build(pending / path.name)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    (pending / path.name).rename(path)
    pending.rmdir()


def _capture(path, case, rules):
    from .qualification_capture import capture
    capture(path, "practice", case, rules["seeds"]["practice"] + int(case[1:]),
            rules["cases"][case], texture=case in rules["bake"])


def _inputs(path, case, rules, *, layout="practice"):
    labels = path / "evaluation"
    meta = verify._json(labels / "parameters.json")
    expected = rules["seeds"][layout] + int(case[1:])
    if (path.name != case or meta["layout"] != layout or meta["case"] != case
            or meta["seed"] != expected or meta["count"] != rules["cases"][case] or meta["fps"] != 15):
        raise ValueError(f"wrong {layout} capture for {case}")
    views = labels / "views.npz"
    bake = case in rules["bake"]
    if (verify._digest(labels / "truth.npz") != meta["truth_sha256"] or views.is_symlink()
            or views.exists() != bake or ("views_sha256" in meta) != bake
            or bake and verify._digest(views) != meta["views_sha256"]):
        raise ValueError(f"wrong evaluation files for {case}")
    plate = np.eye(4)
    plate[:3, 3] = (.315, 0., .087)
    _, _, _, shared = verify._recordings(path, meta, Wrist(_ARM, _EYE, plate))
    return dict(parameters=verify._digest(labels / "parameters.json"), shared=shared,
                sensors=meta["sensors"], seed=expected)


def _command(source, target, variant, case, rules, *, lidar_voxel_m=.04, refine_wrist=False,
             refine_lidar=False):
    cmd = [sys.executable, "-m", "workbench.research.experiments.slam.qualification_replay",
           str(source / MODES[variant]), str(target), variant]
    if refine_wrist and variant in ("rgbd", "stereo"):
        cmd.append("--refine-wrist")
    if refine_lidar and MODES[variant] == "lidar":
        cmd.append("--refine-lidar")
    if MODES[variant] == "lidar" and lidar_voxel_m != .04:
        cmd.extend(("--lidar-voxel-m", str(lidar_voxel_m)))
    if variant in rules["selected"] and case in rules["bake"]:
        cmd.append("--bake")
        if case in rules["raw"]:
            cmd.append("--raw")
    return cmd


def _replay(source, target, variant, case, rules, *, lidar_voxel_m=.04, refine_wrist=False,
            refine_lidar=False):
    cmd = _command(source, target, variant, case, rules, lidar_voxel_m=lidar_voxel_m,
                   refine_wrist=refine_wrist, refine_lidar=refine_lidar)
    print(case, variant, flush=True)
    with (target.parent / "replay.log").open("x") as log:
        # Resolve local projects before any other paths supplied by the dev
        # environment. Keep its scientific and ROS dependencies available.
        paths = [str(path.resolve()) for path in _PROJECTS.values()]
        if os.environ.get("PYTHONPATH"):
            paths.append(os.environ["PYTHONPATH"])
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800,
                       env={**os.environ, **_THREADS, "PYTHONPATH": os.pathsep.join(paths)})
    (target.parent / "replay.log").rename(target / "replay.log")
    verify._json(target / "cell.json")


def _receipt(path, dependencies):
    hashes = {}
    for f in sorted(path.rglob("*")):
        if f.is_symlink():
            raise ValueError(f"unexpected symlink in {path}")
        if f.is_file() and f != path / "receipt.json":
            hashes[str(f.relative_to(path))] = verify._digest(f)
    return dict(files=hashes, dependencies=dependencies)


def _evidence(path, dependencies, build):
    def generate(target):
        build(target)
        _pin(target / "receipt.json", _receipt(target, dependencies))

    _publish(path, generate)
    if verify._json(path / "receipt.json") != _receipt(path, dependencies):
        raise ValueError(f"changed evidence at {path}")


def _summarize(root, cases, variants, rules):
    status = {}
    for case in cases:
        row = verify._json(root / "scores" / case / "scores.json")
        if (row["layout"] != "practice" or row["case"] != case
                or row["seed"] != rules["seeds"]["practice"] + int(case[1:])
                or set(row["variants"]) != set(variants)):
            raise ValueError("score matrix mismatch")
        status[case] = {v: row["variants"][v]["gate"]["status"] for v in variants}
    candidates = [status[c][v] for c, v in product(cases, variants) if v in rules["selected"]]
    summary = dict(layout="practice", cells=status, selected_cells=len(candidates),
                   full_practice=set(cases) == set(rules["cases"]) and set(variants) == set(rules["variants"]),
                   qualification_eligible=False,
                   pending=["document metric and budget rationale", "freeze candidate, source diff, settings, "
                            "evaluator, inputs and criteria before any unseen layout"])
    _pin(root / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return 2 if set(candidates) - {"pass", "fail"} else int("fail" in candidates)


def run(root: Path, stage: str, *, cases=None, variants=None, workers=1, captures=None, resume=False,
        lidar_voxel_m=.04, refine_wrist=False, refine_lidar=False):
    rules = verify._json(RULES)
    if (tuple(rules["cases"]) != _CASES or set(rules["variants"]) != set(MODES)
            or set(rules["selected"]) != verify._BAKED or rules["bake"] != ["S07", "S10"]
            or rules["raw"] != ["S07"]):
        raise ValueError("matrix and evaluator disagree")
    cases = _selection(cases, rules["cases"])
    variants = _selection(variants, rules["variants"])
    if lidar_voxel_m not in LIDAR_VOXELS:
        raise ValueError("invalid LiDAR final map voxel")
    if stage not in ("capture", "replay", "score", "all") or type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("invalid phase or worker count")
    external = captures is not None
    if not resume and (stage == "score" or (stage == "replay" and not external)):
        raise ValueError("existing stages require --resume or an external replay input")
    source = captures if external else root / "practice"
    if source.name != "practice" or any(p.is_symlink() for p in (source, *source.parents)):
        raise ValueError("only a practice capture directory is supported")
    if external and (root.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(root.resolve())):
        raise ValueError("external captures must be outside the output tree")
    plan = dict(layout="practice", cases=cases, variants=variants, captures=str(source.resolve()),
                python=sys.version, numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__,
                executable=sys.executable, workers=workers, origins=_origins(), lidar_voxel_m=lidar_voxel_m,
                threads=_THREADS, files=_source())
    if refine_wrist:
        if not {"rgbd", "stereo"}.intersection(variants):
            raise ValueError("no visual variant for wrist refinement")
        plan["refine_wrist"] = True
    if refine_lidar:
        if not any(MODES[v] == "lidar" for v in variants):
            raise ValueError("no LiDAR variant for LiDAR refinement")
        plan["refine_lidar"] = True
    cv2.setNumThreads(1)
    with _locked(root, resume, plan) as check_sources:
        if resume and (root / "results").exists() and not (root / "inputs.json").is_file():
            raise ValueError("missing input fingerprints")
        inputs = {}
        for case in cases:
            if not external and stage in ("capture", "all"):
                _publish(source / case, lambda path: _capture(path, case, rules))
            inputs[case] = _inputs(source / case, case, rules)
        _pin(root / "inputs.json", inputs)
        if stage == "capture":
            return 0
        provenance = dict(matrix=verify._digest(root / "matrix.json"),
                          inputs=verify._digest(root / "inputs.json"))

        def cell(key):
            case, variant = key
            target = root / "results" / case / variant
            if stage == "score" and not target.is_dir():
                raise ValueError(f"incomplete replay matrix at {target}")
            _evidence(target, dict(provenance, case=case, variant=variant),
                      lambda path: _replay(source / case, path, variant, case, rules,
                                           lidar_voxel_m=lidar_voxel_m,
                                           refine_wrist=refine_wrist, refine_lidar=refine_lidar))
            row = verify._json(target / "cell.json")
            refined = refine_wrist and variant in ("rgbd", "stereo")
            if (row.get("refine_wrist", False) is not refined
                    or row.get("refine_lidar", False) is not (refine_lidar and MODES[variant] == "lidar")
                    or row["variant"] != variant or row["shared_sha256"] != inputs[case]["shared"]
                    or row.get("voxel_m", .04) != (lidar_voxel_m if MODES[variant] == "lidar" else .04)
                    or row["sensor_digest"] != inputs[case]["sensors"][MODES[variant]]):
                raise ValueError(f"wrong replay input at {target}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(cell, product(cases, variants)))
        # No score is computed before every requested replay has completed.
        for case in cases:
            target = root / "scores" / case
            if stage == "replay" and not target.exists():
                continue
            replays = {v: verify._digest(root / "results" / case / v / "receipt.json") for v in variants}
            _evidence(target, dict(provenance, case=case, replays=replays), lambda path: score_case(
                source / case, root / "results" / case, variants, rules, path, lidar_voxel_m=lidar_voxel_m))
        if stage == "replay":
            return 0
        check_sources()
        return _summarize(root, cases, variants, rules)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("capture", "replay", "score", "all"))
    parser.add_argument("--cases", nargs="+", choices=_CASES)
    parser.add_argument("--variants", nargs="+", choices=MODES)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--lidar-voxel-m", type=float, choices=LIDAR_VOXELS, default=.04,
                        help="LiDAR final integration only. All visual controls stay at .04 m.")
    parser.add_argument("--refine-wrist", action="store_true",
                        help="evaluate joint denoising in RGB-D and stereo final graphs only")
    parser.add_argument("--refine-lidar", action="store_true",
                        help="evaluate additional LiDAR constraints in practice final graphs only")
    parser.add_argument("--captures", type=Path, help="existing read-only PATH/practice")
    parser.add_argument("--resume", action="store_true")
    try:
        return run(**vars(parser.parse_args()))
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
