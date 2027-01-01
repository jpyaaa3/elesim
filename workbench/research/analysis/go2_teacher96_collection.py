"""Collect verified Teacher96 diagnostics from local, possibly partial mirrors.

python3 -m workbench.research.analysis.go2_teacher96_collection \
    --base bound320 --panels v2-review1256/recovered \
    --results v2-review1261/recovered --out NEW

The 40 public source rows always remain in panels.csv. Panel comparisons are
remote 15-field observations unless the reproduced NPZ was also collected.
Only complete, non-conflicting live ranks enter combined/. Its files may be
hard links to evidence, so all consumers must treat them as read-only.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from . import go2_teacher96_catalog as catalog
from . import go2_teacher96_compare as compare
from .go2_gen2_deadline_transfer_pairs import require
from ..support import go2_teacher96_bench as bench

FIELDS = ("rows", "write", "robust_feedback", "robust_targets", "robust_phase", "arm_log",
          "held_samples", "rl_index", "rl_options", "g2_support", "gen2_reaction", "source",
          "gen2_material", "rl_sensors", "g2_motion")
LIVE = ("P.npz", "high.npz", "low.npz", "high-replay.npz", "low-replay.npz",
        "high.json", "low.json", "proof.json")
REFINE = ("P.npz", "action.npz", "action-replay.npz", "search.jsonl")
PACKET = "f4e57c6852e6f85ddf055477deca610f180a3f986ea1e2ebe57558a44d65010f"


def _safe(path):
    require(".." not in path.parts and not any(p.is_symlink() for p in (path, *path.parents)),
            "indirect path "+str(path))
    return path


def _read(path, expected=None):
    _safe(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    require(path.is_file(), "not a file "+str(path))
    data = path.read_bytes()
    if expected is not None:
        require(len(data) == expected["bytes"] and catalog.digest(data) == expected["sha256"],
                "artifact mismatch "+str(path))
    return data


@dataclass
class Attempt:
    root: Path
    result: dict
    manifest: dict
    receipt: dict
    result_sha256: str

    def file(self, filename):
        rel = "work/trials/"+filename
        return _read(self.root/rel, self.manifest["artifacts"][rel])

    def provenance(self):
        return dict(attempt=self.root.name, manifest=self.result["manifest"],
                    result=self.result_sha256,
                    receipt=self.manifest["artifacts"]["work/trials/receipt.json"]["sha256"])


def _verify_inputs(inputs, original, lane, sources):
    expected = original["inputs"].copy()
    if lane in ("live", "zero", "scale"):
        expected["solver_source"] = inputs["solver_source"]
    if lane=="scale":
        expected["scale"]=inputs["scale"]
    if lane == "refine":
        require(inputs["packet"]["."]["sha256"] == PACKET, "unregistered proposal packet")
        expected["packet"] = inputs["packet"]
    if lane != "panel":
        require(inputs["catalog"]["."]["sha256"] == catalog.INVENTORY, "wrong inventory")
        require({k:v["sha256"] for k, v in inputs["tapes"].items()} == sources, "wrong public tapes")
        expected.update(catalog=inputs["catalog"], tapes=inputs["tapes"])
    require(inputs == expected, "unregistered panel inputs")


def _attempt(job, name, lane, original, sources):
    result_bytes = _read(job/"result.json")
    result = json.loads(result_bytes)
    require(re.fullmatch(r"try-[0-9]+", result["attempt"]) and result["job"] == name
            and result["gpu"] == bench.GPU, "wrong attempt, panel or GPU")
    root = job/result["attempt"]
    raw = _read(root/"manifest.json")
    require(catalog.digest(raw) == result["manifest"], "stale result manifest link")
    m = json.loads(raw)
    require(m["schema_version"] == 1 and m["benchmark"] == "teacher96" and m["family"] == "walking"
            and m["complete"] is True and m["accepted"] is True and m["scope"]["task"] == name
            and m["scope"]["training"] is False and m["scope"]["promote"] is False,
            "not a completed diagnostic")
    executor = m["executor"]
    sim = executor["roles"]["sim"]
    require(executor["gpu_uuid"] == bench.GPU and executor["install_uuid"] == bench.INSTALL
            and sim["image_id"] == bench.IMAGE and sim["service"] == bench.SERVICE, "wrong executor")
    stage, = m["stages"]
    command = stage["command"]
    worker = "live" if lane in ("zero","scale") else lane
    module = bench.MODULE if lane == "panel" else "workbench.research.experiments.go2_teacher96_"+worker
    require(stage["exit_code"] == 0 and command[command.index("--module")+1] == module, "wrong worker")
    if lane in ("live","zero","scale"):
        require(("--scale" in command) == (lane=="scale"), "unexpected scale test")
        require(("--zero" in command) == (lane=="zero"), "unexpected solver use")
        require(("--transition" in command) == job.name.startswith("transition-"),"mixed studies")
        require(command[command.index("--ranks")+1] == result["ranks"], "wrong live ranks")
    if lane == "refine":
        require("refine-"+command[command.index("--mode")+1] == job.name, "wrong refinement mode")
    _verify_inputs(m["inputs"], original, lane, sources)
    for name in ("plan.json", "work/metadata/probe.json"):
        path = _safe(root/name)
        if path.exists():
            data = json.loads(_read(path, m["artifacts"][name]))
            if name == "plan.json":
                require(data["scope"] == m["scope"], "different plan scope")
            else:
                key = module.replace(".", "/")+".py"
                require(data["exit"] == 0 and data["module"] == module
                        and data["entry_source_sha256"] == m["source"]["code_sha256"][key],
                        "different probe")
    attempt = Attempt(root, result, m, {}, catalog.digest(result_bytes))
    receipt = json.loads(attempt.file("receipt.json"))
    require(receipt["accepted"] is True and m["decision"]["accepted"] is True
            and m["decision"]["complete"] is True and m["decision"]["result"] == receipt,
            "unlinked collection receipt")
    if lane != "panel":
        require(result["evidence"] == receipt and receipt["training"] is False
                and receipt["promote"] is False, "different result receipt")
    if lane == "live":
        handoff = job.name.startswith(("live-handoff-", "transition-handoff-"))
        require(receipt.get("handoff", False) is handoff and ("--handoff" in command) == handoff,
                "wrong handoff study")
        loaded = job.name.startswith(("live-handoff-loaded-", "transition-handoff-loaded-"))
        require(receipt.get("loaded_restart", False) is loaded and ("--loaded-restart" in command) == loaded,
                "wrong restart authority")
        limited = job.name.startswith(("live-handoff-loaded-limited-", "transition-handoff-loaded-limited-"))
        require(receipt.get("limited", False) is limited and ("--limited" in command) == limited,
                "wrong residual optimizer")
        front = job.name.startswith(("live-handoff-loaded-limited-front-", "transition-handoff-loaded-limited-front-"))
        require(receipt.get("front_transfer", False) is front and ("--front-transfer" in command) == front,
                "wrong transfer gate")
        cycle = job.name.startswith(("live-handoff-loaded-cycle-", "transition-handoff-loaded-cycle-"))
        require(receipt.get("one_cycle", False) is cycle and ("--one-cycle" in command) == cycle,
                "wrong restart end rule")
        if handoff:
            require("workbench/research/experiments/go2_teacher96_handoff.py"
                    in m["source"]["code_sha256"], "missing contact predictor")
        proof = receipt["oracle"]
        backend = m["inputs"]["solver_source"]["elesim_sim/robot/go2/pympc_solver.py"]
        solver = m["source"]["code_sha256"]["workbench/research/experiments/go2_teacher96_solver.py"]
        require(proof["ready"] is True and proof["backend"] == backend["sha256"]
                and proof["solver"] == solver, "unlinked optimizer")
    require(catalog.digest(attempt.file("engine.json")) == bench.ENGINE, "wrong physics engine")
    attempt.receipt = receipt
    return attempt


def _fields(check):
    diff = check["different"]
    require(isinstance(diff, dict) and set(diff) <= set(FIELDS) and check["same"] is (not diff),
            "inconsistent 15-field comparison")
    for item in diff.values():
        require(type(item["first"]) is int and len(item["shape"]) == 2
                and all(isinstance(s, list) and all(type(n) is int and n >= 0 for n in s)
                        for s in item["shape"]) and math.isfinite(item.get("max_abs_first", 0)),
                "inconsistent first-difference report")
    return diff


def _panel(a, groups, original, base):
    receipt = a.receipt
    files = receipt["files"]
    checks = a.result["evidence"]
    require(a.result["ranks"] is None and receipt["scope"] == "collection only, no motion verdict"
            and checks["engine"] == bench.ENGINE and checks["training"] is False
            and checks["promote"] is False and checks["original_gpu"] == original["executor"]["gpu_uuid"]
            and checks["original_sim"] == original["executor"]["roles"]["sim"]["image_id"],
            "different reproduction evidence")
    old = original["artifacts"]
    new = a.manifest["artifacts"]
    prefix = "work/trials/results/"
    names = {k[len(prefix):] for k in old if k.startswith(prefix) and k.endswith(".npz")}
    require(set(files) == names and len(files) == 16 and
            all(new[prefix+k]["sha256"] == v for k, v in files.items()), "unlinked files")
    source = {c["source"]:c for c in checks["checks"]}
    require(len(checks["checks"]) == len(source) == len(groups), "missing or repeated comparison")
    verified = {}
    for filename, rows in groups.items():
        record = rows[0]
        pin = record["sha256"]
        check = source[pin]
        require(old[prefix+filename]["sha256"] == pin and check["copy"] == files[filename]
                and check["ranks"] == [int(r["rank"]) for r in rows], "source/copy mismatch")
        diff = _fields(check)
        copy = _safe(a.root/prefix/filename)
        if copy.exists():
            _read(copy, new[prefix+filename])
            origin = base/record["relative_to_bound320"]
            _read(origin, old[prefix+filename])
            require(bench.differences(origin, copy, rows) == check, "different local replay")
        verified[filename] = dict(copy=files[filename], status="drift" if diff else "matched",
                                  fields=15, differences=diff, local_recheck=copy.exists(),
                                  **a.provenance())
    return verified


def _failure(exc, path):
    status = "invalid"
    if isinstance(exc, FileNotFoundError):
        status = "partial" if path.exists() else "missing"
        if status == "partial" and not (path/"result.json").exists():
            errors = sorted(path.glob("try-*-error.json"))
            if errors:
                status = "failed"
                try:
                    return dict(status=status, error=str(json.loads(_read(errors[-1]))["error"])[:360])
                except compare.ERRORS:
                    pass
    return dict(status=status, error=f"{type(exc).__name__} {str(exc)[:360]}")


def _originals(base):
    groups = catalog._inventory()
    manifests = catalog._manifests(base, groups)
    panels, sources = {}, {}
    for folder, entries in groups.items():
        name = folder.name.removeprefix("jobs-")
        rows = {filename:[row for row, _ in window] for filename, window in entries.items()}
        sources.update({r[0]["relative_to_bound320"]:r[0]["sha256"] for r in rows.values()})
        panels[name] = (rows, manifests[folder])
    require(len(sources) == 40, "unexpected source count")
    # Pair jobs alone replace one legacy loader with a pinned, compatible loader.
    loader = "go2_gen2_engine.py"
    spec = panels["control120610b0"][1]["inputs"]["research"][loader]
    require(spec["sha256"] == bench.LOADER, "wrong compatibility loader")
    for name, (_, manifest) in panels.items():
        if name.startswith("pair1017"):
            manifest["inputs"]["research"][loader] = spec
    return panels, sources


def _panel_rows(base, root, panels, sources):
    rows = []
    for name, (groups, original) in panels.items():
        job = root/name
        try:
            a = _attempt(job, name, "panel", original, sources)
            checked = _panel(a, groups, original, base)
        except compare.ERRORS as exc:
            checked = {filename:_failure(exc, job) for filename in groups}
        for filename, group in groups.items():
            rows.append(dict(panel=name, filename=filename, source=group[0]["sha256"],
                             ranks=[int(r["rank"]) for r in group], **checked[filename]))
    return sorted(rows, key=lambda row:row["ranks"][0])


def _publish(trials, destination, files):
    """Only expose a rank once every output byte has passed a second check."""
    _safe(destination)
    require(not destination.exists(), "duplicate live rank")
    with TemporaryDirectory(dir=destination.parent, prefix=".pending-") as tmp:
        stage = Path(tmp)/"rank"
        stage.mkdir()
        for name, spec in files.items():
            require(name in LIVE, "unexpected live artifact")
            source = _safe(trials/name)
            target = stage/name
            try:
                os.link(source, target, follow_symlinks=False)
            except OSError:
                _read(source, spec)
                with source.open("rb") as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            _read(target, spec)
        stage.rename(destination)


def _trial_files(a, rank, expected):
    prefix = f"work/trials/{rank:03d}/"
    files = {key[len(prefix):]:spec for key, spec in a.manifest["artifacts"].items()
             if key.startswith(prefix) and key.endswith((".npz", ".json", ".jsonl"))}
    require(set(files) == set(expected), "different recorded file set")
    for name, spec in files.items():
        data = _read(a.root/prefix/name, spec)
        if name == "search.jsonl":
            rows = [json.loads(line) for line in data.splitlines()]
            require(len(rows) == 99 and data.endswith(b"\n")
                    and all((r["generation"], r["i"]) == divmod(i, 33) for i, r in enumerate(rows)),
                    "truncated or reordered search ledger")
        elif name.endswith(".npz"):
            with np.load(a.root/prefix/name, allow_pickle=False) as z:
                require({"rows", "write"} <= set(z.files)
                        and (name == "P.npz" or set(compare.TEACHER) <= set(z.files)), "missing NPZ keys")
    return files


def _live_header(job, panels, sources, *, transition=False):
    key, = [name for name in panels if job.name.endswith("-"+name)]
    prefix = "transition-" if transition else "live-"
    require(re.fullmatch(prefix+"[a-z0-9-]{1,36}-"+key, job.name), "wrong live id")
    groups, original = panels[key]
    a = _attempt(job, key, "live", original, sources)
    ranks = [int(v) for v in a.result["ranks"].split(",")]
    eligible = {int(r["rank"]) for rows in groups.values() for r in rows}
    suite = compare.TRANSITIONS if transition else bench.PILOT
    scope = "transition diagnosis" if transition else "diagnostic collection only"
    require(set(ranks) <= eligible.intersection(suite) and len(set(ranks)) == len(ranks)
            and a.receipt["scope"] == scope
            and set(a.receipt["records"]) == set(map(str, ranks)), "unexpected live panel")
    return a, ranks


def _live_rank(a, rank):
    files = _trial_files(a, rank, LIVE)
    path = a.root/f"work/trials/{rank:03d}"
    proof = json.loads(_read(path/"proof.json", files["proof.json"]))
    require(proof == a.receipt["records"][str(rank)], "proof does not match receipt")
    for branch in ("high", "low"):
        data = json.loads(_read(path/(branch+".json"), files[branch+".json"]))
        with np.load(path/(branch+".npz"), allow_pickle=False) as tape:
            updates = int(tape["teacher_active"].sum())
        require(isinstance(data, list) and len(data) == proof[branch]["queries"]
                and updates == proof[branch]["changes"], "wrong live counts")
    return path, files


def _handoff_version(attempt):
    if not attempt.receipt.get("handoff"):
        return None
    code = attempt.manifest["source"]["code_sha256"]
    hashes = {name: code[f"workbench/research/experiments/go2_teacher96_{name}.py"]
              for name in ("action", "solver", "live", "handoff")}
    return dict(hashes=hashes, front_transfer=attempt.receipt.get("front_transfer", False),
                limited=attempt.receipt.get("limited", False),
                loaded_restart=attempt.receipt.get("loaded_restart", False),
                one_cycle=attempt.receipt.get("one_cycle", False))


def _same_version(jobs):
    versions = [item["handoff"] for item in jobs if item["status"] == "collected"]
    require(not versions or all(v == versions[0] for v in versions),
            "cannot pool different support predictors or restart rules")
    return versions[0] if versions else None


def _live(roots, panels, sources, combined, *, transition=False):
    all_jobs = {}
    by_rank = defaultdict(list)
    for root in roots:
        for job in sorted(root.glob("transition-*" if transition else "live-*")):
            try:
                attempt, ranks = _live_header(job, panels, sources, transition=transition)
                all_jobs[str(job)] = dict(status="collected", ranks=ranks,
                                          handoff=_handoff_version(attempt), **attempt.provenance())
                for rank in ranks:
                    by_rank[rank].append(attempt)
            except compare.ERRORS as exc:
                all_jobs[str(job)] = _failure(exc, job)
    rows = []
    for rank in (compare.TRANSITIONS if transition else bench.PILOT):
        record = dict(rank=rank, status="missing")
        if by_rank[rank]:
            a = by_rank[rank][0]
            try:
                require(len(by_rank[rank]) == 1, "multiple attempts claim the same rank")
                path, files = _live_rank(a, rank)
                _publish(path, combined/f"{rank:03d}", files)
                record.update(status="collected", job=str(a.root.parent),
                              files={k:s["sha256"] for k, s in files.items()}, **a.provenance())
            except compare.ERRORS as exc:
                record.update(_failure(exc, a.root))
        rows.append(record)
    return all_jobs, rows


def _zero(base,roots,panels,sources):
    checks=[]
    for rank in (5,2,24):
        row=bench.rows()[rank-1]
        name=bench.panel(row)
        entry=dict(rank=rank,status="missing")
        checks.append(entry)
        jobs=[p for root in roots for p in root.glob("zero-*-"+name)]
        if not jobs:
            continue
        job=jobs[0]
        try:
            require(len(jobs)==1,"duplicate zero check")
            a=_attempt(job,name,"zero",panels[name][1],sources)
            proof=a.receipt["zero"]
            require(a.result["ranks"]==str(rank) and proof["rank"]==rank
                    and proof["source"]==row["sha256"] and "oracle" not in a.receipt
                    and a.receipt["scope"]=="zero controller collection","wrong zero entry")
            _trial_files(a,rank,("P.npz","zero.npz"))
            folder=a.root/"work/trials"/f"{rank:03d}"
            parent=bench.differences(base/row["relative_to_bound320"], folder/"P.npz", [row])
            output=bench.differences(folder/"P.npz", folder/"zero.npz", [row])
            with np.load(folder/"zero.npz",allow_pickle=False) as data:
                ticks=len(data["write"])
                require(not data["teacher_active"].any() and not data["teacher_action"].any()
                        and ticks==proof["ticks"] and len(data["teacher_action"])==ticks,
                        "student or controller not neutral")
            ok=(parent["source"]==row["sha256"] and parent["same"] and output["same"]
                and ticks==int(row["end_exclusive"]) and proof["equal"] is True
                and proof["eligible"]>0)
            entry.update(status="matched" if ok else "drift",parent=parent,output=output,
                         proof=proof,**a.provenance())
        except compare.ERRORS as error:
            entry.update(_failure(error,job))
    return checks


def _refine(roots, panels, sources):
    modes = {}
    for mode in compare.MODES:
        jobs = [root/("refine-"+mode) for root in roots]
        found = [job for job in jobs if job.exists() or job.is_symlink()]
        if not found:
            modes[mode] = dict(status="missing")
            continue
        job = found[0]
        try:
            require(len(found) == 1, "multiple roots for refinement mode")
            key = "control120620b0"
            a = _attempt(job, key, "refine", panels[key][1], sources)
            receipt = a.receipt
            stats = receipt["refinement"]
            require(a.result["ranks"] == "24" and receipt["scope"] == "one action-space query"
                    and stats["mode"] == mode and stats["begin"] == 448 and stats["samples"] == 99
                    and stats["physical_replays"] is True and stats["matched"] is True,
                    "different refinement")
            files = _trial_files(a, 24, REFINE)
            modes[mode] = dict(status="collected", trials=str((a.root/"work/trials").absolute()),
                               files={k:s["sha256"] for k, s in files.items()}, **a.provenance())
        except compare.ERRORS as exc:
            modes[mode] = _failure(exc, job)
    return modes


def _csv(path, rows):
    fields = ("panel", "filename", "ranks", "source", "copy", "status", "fields", "local_recheck",
              "attempt", "manifest", "result", "receipt", "error", *("field_"+key for key in FIELDS))
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            item = dict(row)
            differences = item.pop("differences", None)
            if differences is not None:
                for key in FIELDS:
                    item["field_"+key] = ("same" if key not in differences else
                                         "drift@"+str(differences[key]["first"]))
            item["ranks"] = ",".join(map(str, item["ranks"]))
            writer.writerow(item)


def collect(base, panels_root, results_roots, out):
    _safe(base)
    for root in (panels_root, *results_roots):
        _safe(root)
        require(not out.absolute().is_relative_to(root.absolute()), "keep output outside source trees")
    _safe(out)
    require(not out.exists(), "output already exists")
    panels, sources = _originals(base)
    rows = _panel_rows(base, panels_root, panels, sources)
    out.mkdir(parents=True, exist_ok=False)
    _csv(out/"panels.csv", rows)
    combined = out/"combined"
    combined.mkdir()
    live_jobs, live = _live(results_roots, panels, sources, combined)
    refine = _refine(results_roots, panels, sources)
    zero = _zero(base, results_roots, panels, sources)
    summary = dict(originals=dict(Counter(row["status"] for row in rows)),
                   live_jobs=dict(Counter(row["status"] for row in live_jobs.values())),
                   live=dict(Counter(row["status"] for row in live)),
                   zero=dict(Counter(row["status"] for row in zero)),
                   refinement=dict(Counter(row["status"] for row in refine.values())))
    report = dict(summary=summary, originals=rows, live_jobs=live_jobs, live=live, refinement=refine, zero=zero,
                  training=False, promote=False, inventory=catalog.INVENTORY,
                  scope="Collection integrity only. Remote comparisons are not local physics replays.")
    if any(list(root.glob("transition-*")) for root in results_roots):
        edge=out/"transition-raw"
        edge.mkdir()
        edge_jobs,entries=_live(results_roots,panels,sources,edge,transition=True)
        report.update(transition_jobs=edge_jobs,transition=entries)
        summary["transition"]=dict(Counter(r["status"] for r in entries))
        compare.main(["--base",str(base),"--inventory",str(catalog.MAP/"teacher96_inventory.csv"),
                      "--root",str(edge),"--transition","--out",str(out/"transition")])
    report["handoff"] = _same_version([*live_jobs.values(), *report.get("transition_jobs", {}).values()])
    if any(r["status"] == "collected" for r in live):
        compare.main(["--base", str(base), "--inventory", str(catalog.MAP/"teacher96_inventory.csv"),
                      "--root", str(combined), "--ranks", "pilot", "--out", str(out/"live")])
        summary["live_comparison"] = json.loads(_read(out/"live/report.json"))["summary"]["status"]
    with (out/"report.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    return report


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    for name in ("base", "panels", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--results", type=Path, action="append", default=[],
                   help="Local results root for live-* and refine-* jobs. Repeat for separate roots.")
    a = p.parse_args(argv)
    report = collect(a.base, a.panels, a.results, a.out)
    print(json.dumps(report["summary"]))
    for mode, data in report["refinement"].items():
        if data["status"] == "collected":
            print(mode, data["trials"])


if __name__ == "__main__":
    main()
