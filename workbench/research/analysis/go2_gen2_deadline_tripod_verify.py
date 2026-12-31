"""Read local public 1159 receipts. No simulation, raw NPZ replay or promotion."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

REPO = Path(__file__).resolve().parents[3]
CPU = "v2-rescore1169"
CHECK = "v2-check1170"
STAGES = {
    CPU: "94b2de3a5980bf36b28ce24ae015499c21051fb453ca1bc4f8b7a2ab2331760e",
    CHECK: "603ba2fd97c244d40ef912a35f1bc7cdf259dd8872f1ce398d4f0cd880651db8",
}
ORIGINAL = "02909441bce9dc90ce6dce8dff143066cb1f6ad9702b882e0224c801acd64054"
FIXED = "4f6b91c972c01d7c0e72db0915ecdc890c840c3ece2050b126ae454dd2d35bb7"
ROLES = {"parent", "off"}
# The smallest possible recorded pitch when a signal strictly over 4° is
# serialized as float32. The original unrounded signal lives in the remote NPZ.
MIN_PITCH = min(math.radians(4), struct.unpack("f", struct.pack("f", math.radians(4)))[0])


def require(ok, context):
    if not ok:
        raise ValueError(context)


def content(path):
    require(path.resolve() == path and path.is_file(), path)
    return path.read_bytes()


def digest(path):
    return hashlib.sha256(content(path)).hexdigest()


def read(path):
    return json.loads(content(path))


def manifest(path):
    entries = {}
    for line in content(path).decode().splitlines():
        pin, sep, key = line.partition("  ")
        require(sep and key and key not in entries and re.fullmatch("[a-f0-9]{64}", pin), path)
        entries[key] = pin
    return entries


def stages(base):
    for stage, pin in STAGES.items():
        path = base / stage / "stage.sha256"
        require(digest(path) == pin, path)
        # Only these pinned manifests can supply repository-relative names.
        for key, expected in manifest(path).items():
            require(digest(REPO / key) == expected, key)


def evidence(base, name):
    root = base / CHECK
    path = root / (name + ".ok")
    keys = ["stage.sha256", name + ".json", f"../{CPU}/stage.sha256"]
    keys.extend(f"../{CPU}/{name}/{f}.json" for f in ("scores", "cpu"))
    keys.extend(f"../{name}/{f}" for f in (
        "acquisition.ok", "run.log", "request.json", "registration.json", "stage.sha256", "files.sha256"))
    keys.extend(f"../v2-deadline968/{name}/{f}.json" for f in ("job", "intent", "result"))
    # Never follow paths supplied by a recovered .ok (including remote absolute paths).
    expected = {key: digest(base / key[3:] if key.startswith("../") else root / key) for key in keys}
    require(manifest(path) == expected, path)
    log = root / (name[-2:] + ".log")
    require(content(log).decode().strip() == f"compared {name} {digest(path)}", log)


def scores(base, name, seed, panel, review=None):
    kit = base / name
    queue = base / "v2-deadline968" / name
    job = read(queue / "job.json")
    result = read(queue / "result.json")
    request = read(kit / "request.json")
    require(digest(queue / "job.json") == result["request"] == read(queue / "intent.json")["request"], queue)
    require(job["kit"] == name and job["gpu"] == request["board"] == 1, name)
    require(request["seed"] == seed and request["study"] == panel, name)
    require(set(job["trials"]) == set(request["groups"]) == {name[3:] + f"b{i}" for i in (0, 1)}, name)
    if result["state"] == "verified":
        proof = kit / "review.ok"
        require(result["review"] == digest(proof), proof)
        require([v for k, v in manifest(proof).items() if k.endswith(f"/{name}/scores.json")]
                == [digest(kit / "scores.json")], proof)
    else:
        require(review and result["state"] == "failed" and result["code"] == 1, result)
        tail = content(kit / "run.log").decode().rstrip().splitlines()[-4:]
        require('go2_gen2_deadline_tripod.py", line 11, in permitted' in tail[0]
                and "loads[rear] < loads[front]" in tail[1]
                and tail[-1].startswith("IndexError: only integers, slices"), kit / "run.log")
    folder = kit
    if review is not None:
        folder = base / CPU / name
        reg = read(kit / "registration.json")
        require(reg["core"] == name and all(reg[k] == v for k, v in request.items()), name)
        require(reg["source"] == digest(kit / "stage.sha256"), name)
        require(job["pin"] == digest(kit / "files.sha256"), name)
        require(manifest(kit / "files.sha256")["request.json"] == digest(kit / "request.json"), name)
        receipt = folder / "cpu.json"
        require(digest(receipt) == review, receipt)
        cpu = read(receipt)
        require(cpu["promote"] is False and cpu == dict(
            state="rescored", gpu_state=result["state"], promote=False, request=result["request"],
            result=digest(queue / "result.json"), acquisition=digest(kit / "acquisition.ok"),
            stage=STAGES[CPU], original=ORIGINAL, fixed=FIXED, scores=digest(folder / "scores.json")), receipt)
        if result["state"] == "verified":
            require(read(folder / "scores.json") == read(kit / "scores.json"), name)
    data = read(folder / "scores.json")
    require(data["public"] is True and data["sealed"] is False and data["promote"] is False, folder)
    require(data["seed"] == seed and data["study"] == panel and set(data["records"]) == ROLES, folder)
    for rows in data["records"].values():
        for scene, row in rows.items():
            ev = row["evidence"]
            require(ev["gpu"] == job["uuid"] and ev["job"] in job["trials"] and row["scene"] == scene, scene)
    return data["records"], result["state"]


def compare(row, old, new):
    scene = old["scene"]
    require(old["checkpoint"] == new["checkpoint"] and old["evidence"]["gpu"] == new["evidence"]["gpu"], scene)
    order, writer = row["order"], row["writer"]
    ticks = new["ticks"]
    require(ticks == writer["ticks"] and ticks > 0, scene)
    for t, first, front, rear, pitch, before, after, *loads in order:
        require(int(t) == t and 0 <= t < ticks and first in (2, 3) and rear == (int(first) ^ 1)
                and front in (0, 1) and len(loads) == 4 and min(loads) > 5
                and loads[int(rear)] < loads[int(front)] and sum(loads[2:]) < .25 * sum(loads)
                and 0 <= before < after and pitch >= MIN_PITCH, scene)
    trigger = int(order[0][0]) if order else None
    require(writer["trigger"] == trigger, scene)
    first = writer["first"]
    if first is None:
        require(old["ticks"] == ticks and old["passed"] == new["passed"], scene)
    else:
        require(trigger is not None and type(first) is int and trigger <= first < min(old["ticks"], ticks), scene)
    # The receipt covers NPZ-only fields. They cannot be derived from score JSON.
    rebuilt = {key: row[key] for key in ("order", "prior", "actual", "writer")}
    rebuilt.update(key=old["key"], trace=len(order), hashes=[v["evidence"]["hash"] for v in (old, new)])
    for key in ("passed", "fault", "stand", "balance", "first_violation"):
        rebuilt[key] = [old[key], new[key]]
    require(json.dumps(row, sort_keys=True, allow_nan=False) == json.dumps(rebuilt, sort_keys=True), scene)


def verify(base):
    base = base.resolve(strict=True)
    stages(base)
    recovered, pending = {}, []
    for slot in ("10", "11", "20", "21"):
        name = "v2-control1159" + slot
        path = base / CHECK / (name + ".json")
        ok = path.with_suffix(".ok")
        if not any(p.exists() or p.is_symlink() for p in (path, ok)):
            pending.append(name)
            continue
        evidence(base, name)
        data = read(path)
        require(data["checker"] == STAGES[CHECK] and data["state"] == "compared"
                and data["promote"] is False and set(data["records"]) == ROLES, name)
        group, index = map(int, slot)
        panel = ("m2", "impact")[index]
        seed = 226100 + group
        source = ("v2-control10361" if group == 1 else "v2-control11341") + str(index)
        old, _ = scores(base, source, seed, panel)
        new, state = scores(base, name, seed, "tripod-" + panel, data["review"])
        for role, rows in data["records"].items():
            require(len(rows) == 16 and rows.keys() == old[role].keys() == new[role].keys(), name)
            for scene, row in rows.items():
                compare(row, old[role][scene], new[role][scene])
        recovered[name] = dict(original_state=state, cpu="rescored", pairs=32,
                               failure="cpu_float_leg_index" if state == "failed" else None)
    if recovered:
        from workbench.research.analysis.go2_gen2_deadline_tripod_report import report
        path = base / CHECK / "report.md"
        require(content(path) == report(base).encode(), path)
    return dict(recovered=recovered, pending=pending, promote=False, raw_npz_replayed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bound320", type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(REPO))
    print(json.dumps(verify(args.bound320), indent=2))
