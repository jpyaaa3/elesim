"""Rebind the fixed, public teacher96 queries to their original D2 inputs.

Offline only. Run with --base <bound320> --out <new directory>. Full panel
plans keep their original bytes and checkpoint paths. Per-rank plans are for
diagnostics with a NEW runner, never for bypassing a worker's panel checks.
Hashes of recorded history are for comparing independently replayed prefixes.
They are not a physics snapshot or a certificate that a replay succeeded.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys

import numpy as np

from .go2_compound_score import commanded, solver_audit
from .go2_gen2_deadline_motor_pair import validated_output
from .go2_gen2_deadline_transfer_pairs import contents, require
from .go2_wrench_map_ground import phases
from .go2_wrench_map_traces import upper
from ..experiments.go2_gen2_phase_roles import WEIGHTS

ROOT = Path(__file__).resolve().parents[3]
MAP = ROOT/"workbench/evidence/curated/planning/go2_wrench_map"
INVENTORY = "79c3d6e5162fb855e2349c63f903046b668bead1b2590125036c32a7dd19079e"
ANCHORS = "b1737586f8cd55abfbb2e67b36f226fa5e3e985a3e23b40d648fbfc92f4838d2"
# sha256 of the sorted job-directory -> raw manifest SHA-256 map. Binds
# every input, checkpoint, receipt and result, including other panel members.
MANIFESTS = "c2453a625e81fef104f248f6ec57a52f63059f40b62f272e804e0496ae8cf910"
PILOT = (1, 2, 3, 4, 5, 6, 7, 23, 24, 28, 36, 71)
WRENCH = ("Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm")
PAYLOAD = Path("v2-scholar1235/dr226102/common/payload")
TREES = dict(sim_source="runtime/docker/sim/app", protocol_source="runtime/common/protocol",
             model="data/models/assemblies/zed-mini", sim_yaml="config/sim/config.yaml",
             arm_camera="data/calibration/cameras/zed_mini.hand_eye.json")
# State at tick b is observed before command b. No wall time, duration, future
# action or future phase. Options are indexed by when they were first sampled.
WRITES = ("write", "trace", "source", "robust_targets", "robust_feedback", "robust_phase",
          "robust_policy_raw", "rl_sensors", "arm_measured", "arm_target", "gen2_material",
          "gen2_reaction", "g2_motion")
INITIAL = ("arm0", "history0", "trim_warm", "held_model", "held_centers", "held_tensors",
           "held_live", "g2_mass", "rl_checkpoint", "rl_updates")


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False).encode()


def digest(data):
    return sha256(data).hexdigest()


def _prefix_arrays(z, tick):
    require(type(tick) is int and 0 <= tick <= len(z["write"]), "invalid prefix tick")
    for key in INITIAL:
        yield key, z[key]
    for key in WRITES:
        require(len(z[key]) >= tick, f"truncated {key}")
        yield key, z[key][:tick]
    yield "rows", z["rows"][:tick+1]
    count = int(1+tick-z["held_ticks"][0])
    for key in ("held_ticks", "held_samples", "g2_support"):
        require(len(z[key]) >= count, f"truncated {key}")
        yield key, z[key][:count]
    yield "rl_index", z["rl_index"][:(tick+1)//2]
    options = z["rl_options"]
    seen = options[:, 0] < tick
    yield "rl_options", options[seen]
    if "rl_early" in z:
        yield "rl_early", z["rl_early"][seen]


def prefix_digest(z, tick):
    """Hash pre-command physics through tick and all preceding motor writes."""
    h = sha256()
    for key, data in _prefix_arrays(z, tick):
        # Unicode widths in NumPy may depend on *later* phase names.
        if data.dtype.kind == "U":
            raw = encode(data.tolist())
            dtype = "unicode"
        else:
            raw = data.tobytes(order="C")
            dtype = data.dtype.str
        h.update(encode([key, dtype, data.shape, len(raw)]))
        h.update(raw)
    return h.hexdigest()


def _verify_tree(root, entries):
    for name, spec in entries.items():
        path = root if name == "." else root/name
        require(len(contents(path, spec["sha256"])) == spec["bytes"], "wrong size "+name)


def _common(payload, inputs):
    for tree, subpath in TREES.items():
        _verify_tree(payload/subpath, inputs[tree])
    return {k: digest(encode(inputs[k])) for k in (*TREES, "engine")}


def _checkpoint(base, tag):
    from ..experiments.go2_gen2_actor import read
    rel = Path(f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz")
    path = base/rel
    require(not path.is_symlink(), "linked actor")
    weights, _, version = read(path, WEIGHTS[tag])
    require(version == 10, "wrong v10 generation")
    return rel, weights


def _bind(case, checkpoints):
    """Identify the actor by weight digest. Physical and training seeds differ."""
    spec = case["robust"]
    require(spec["mode"] == "gen2" and "train_block" not in case and "sigma" not in spec,
            "not a deterministic public replay")
    tag = next((tag for tag, pin in WEIGHTS.items() if pin == spec["sha256"]), None)
    require(tag in checkpoints, "unrecognized actor")
    relative, weights = checkpoints[tag]
    original = Path(spec["path"])
    require(original.is_absolute() and original.parts[-len(relative.parts):] == relative.parts,
            "wrong checkpoint path")
    if case["split"] == "screen":
        require(spec.get("deadline") == "steer-translate-v1"
                and np.array_equal(weights[2], spec.get("anchor"))
                and case["deadline_trial"]["group"] == "m2"
                and case["deadline_trial"]["side"] in ("weak", "new"), "wrong screen actor")
    return tag


def _inventory():
    rows = list(csv.DictReader(StringIO(contents(MAP/"teacher96_inventory.csv", INVENTORY).decode())))
    source = csv.DictReader(StringIO(contents(MAP/"anchors.csv", ANCHORS).decode()))
    anchors = [a for a in source if a["layer"] == "moving"][:96]
    require(len(rows) == len(anchors) == 96, "incomplete anchor list")
    groups = defaultdict(lambda: defaultdict(list))
    for rank, (r, a) in enumerate(zip(rows, anchors), 1):
        require(r["rank"] == a["rank"] == str(rank) and r["source"] == a["source"]
                and r["sha256"] == a["evidence_sha256"] and r["tick"] == a["sample"]
                and r["event"] == a["group"] and r["mass_kg"] == a["extra_kg"], "anchor mismatch")
        path = Path(r["relative_to_bound320"])
        require(not path.is_absolute() and ".." not in path.parts
                and path.name == r["source"]+".npz"
                and path.parts[-5:-1] == ("optimized", "work", "trials", "results"),
                "unexpected source path")
        groups[path.parents[4]][path.name].append((r, a))
    return groups


def _manifests(base, groups):
    manifests = {p: contents(base/p/"optimized/manifest.json") for p in groups}
    require(len(manifests) == 10 and
            digest(encode({p.name: digest(raw) for p, raw in manifests.items()})) == MANIFESTS,
            "changed acquisition manifest set")
    return {p: json.loads(raw) for p, raw in manifests.items()}


def _panel(base, job, m, checkpoints):
    folder = base/job/"optimized/work/trials"
    require(m["accepted"] is True and m["complete"] is True, "incomplete acquisition")
    artifacts = m["artifacts"]
    receipt = json.loads(contents(folder/"receipt.json", artifacts["work/trials/receipt.json"]["sha256"]))
    engine = artifacts["work/trials/engine.json"]["sha256"]
    contents(folder/"engine.json", engine)
    require(receipt["accepted"] is True and len(receipt["files"]) == 16, "incomplete panel")
    cases = []
    for name, pin in receipt["files"].items():
        require(Path(name).name == name and name.endswith(".npz")
                and artifacts["work/trials/results/"+name]["sha256"] == pin, "wrong artifact")
        with np.load(BytesIO(contents(folder/"results"/name, pin)), allow_pickle=False) as z:
            case = json.loads(str(z["case"]))
            require(case.pop("boot") is True and case["name"]+".npz" == name and case["path"] == "D2",
                    "wrong plan member")
            tag = _bind(case, checkpoints)
            actor = tag+"_v10" if case["split"] == "screen" else tag
            require(m["inputs"][actor]["."]["sha256"] == WEIGHTS[tag], "wrong plan checkpoint")
            cases.append(case)
    raw = encode(cases)
    require(digest(raw) == m["inputs"]["cases"]["."]["sha256"], "cannot reconstruct original plan")
    if job.name.startswith("jobs-pair1017"):
        from ..experiments.go2_gen2_deadline_public import check_panel
        local = json.loads(raw)
        for row in local:
            row["robust"]["path"] = str(base/checkpoints[row["gen2_screen"]][0])
        check_panel(local)
    else:
        require(all(c["split"] == "screen" and c["name"].startswith(("actor-", "off-"))
                    for c in cases), "wrong screen panel")
    return cases, raw, engine


def _timeline(z, case, pin, actor):
    _, _, rows = validated_output(z)
    n = len(rows)-1
    require(all(solver_audit(z, case, z["write"])) and json.loads(str(z["solver_meta"])) == {}
            and not str(z["fault"]) and not z["domain_force"].size and not z["g2_applied"].size
            and str(z["plan_hash"]) == pin and str(z["rl_checkpoint"]) == actor
            and int(z["rl_updates"]) == 10 and not case.get("ablate"), "unverified D2 writer")
    require(n == case["n"] + case["tail"] == int(z["domain_ticks"])-1
            and np.array_equal(rows[:, 0], np.arange(n+1))
            and np.array_equal(rows[:, 56:], commanded(case, n))
            and np.array_equal(rows[:-1, 56:], z["robust_feedback"][:, :3])
            and np.array_equal(z["held_ticks"], np.arange(-180, n+1))
            and z["rl_index"].shape == ((n+1)//2, 7), "inconsistent physical clock")
    for key in WRITES:
        require(len(z[key]) == n, "truncated "+key)
    model = case["gen2_carry"]
    require(digest(model["robot_xml"].encode()) == str(z["held_model"])
            and abs(z["g2_mass"].astype(float).sum() - float(z["domain_mass"])) < 1e-4,
            "different mounted model")
    return n


def _query(z, case, entry, wrench, coarse, labels):
    r, a = entry
    t, n = int(r["tick"]), len(z["write"])
    u = z["rows"][:, 56:]
    b, e = max(0, t-24)//2*2, min(t+48, n)
    changes = 1+np.flatnonzero(np.any(u[1:t+1] != u[:t], axis=1))
    since = int(changes[-1]) if changes.size else 0
    active, opts = z["rl_index"][t//2], z["rl_options"]
    channel = []
    for j, i in enumerate(active):
        if i == -1:
            continue
        require(0 <= i < len(opts) and 0 <= opts[i, 0] <= t and opts[i, 1] == j, "bad option")
        channel.append(f"{j}@{int(opts[i, 0])}")
    feet = [foot for foot, load in zip(("FL", "FR", "RL", "RR"), z["robust_feedback"][t, 12:16])
            if load > 5.]
    fields = dict(actor_sha256=str(z["rl_checkpoint"]), initial_key=case["key"], split=case["split"],
                  event=labels[t], command_since=since, vx=u[t, 0], vy=u[t, 1], yaw_rate=u[t, 2],
                  mass_kg=case["gen2_carry"]["expected"]["payload"]["mass_kg"],
                  controller_phase=z["robust_phase"][t], feet_gt5N="|".join(feet) or "none",
                  held_channel_at_tick="|".join(channel) or "none", history_begin=max(0, t-48),
                  history_end=t-1, local_begin=b, local_end_exclusive=e, end_exclusive=n)
    require(all(str(value) == r[k] for k, value in fields.items()), "changed event #"+r["rank"])
    delta = np.linalg.norm((coarse-wrench) / [1., 1., 1., .2, .2, .2])
    require(np.allclose(wrench, [float(a[k]) for k in WRENCH], rtol=0, atol=1e-7)
            and abs(float(r["sensitivity_Neq"]) - delta) < .0000501, "different wrench #"+r["rank"])
    return dict(rank=int(r["rank"]), source_sha256=r["sha256"], tick=t, begin=b, end_exclusive=e,
                event=r["event"], phase=r["controller_phase"], wrench=wrench.tolist(),
                replans=(e-b+7)//8, prefix_sha256=prefix_digest(z, b))


def _worker(inputs):
    watched = ("go2_compound_trial.py", "go2_gen2_run.py", "go2_gen2_phase_worker.py",
               "go2_gen2_engine.py", "go2_gen2_actor.py", "go2_flat_ab.py", "go2_compound_boot.py")
    pins = {k: inputs["research"][k]["sha256"] for k in watched}
    live = ROOT/"workbench/research/experiments"
    different = [k for k in watched if not (live/k).is_file() or digest((live/k).read_bytes()) != pins[k]]
    return dict(research_sha256=digest(encode(inputs["research"])), original_files=pins,
                different_local_files=different)


def _source(base, checkpoints, replay_base, runtime, case, entries, plan_pin):
    first = entries[0][0]
    require(all(r["sha256"] == first["sha256"] for r, _ in entries), "ambiguous source")
    path = first["relative_to_bound320"]
    pin = first["sha256"]
    with np.load(BytesIO(contents(base/path, pin)), allow_pickle=False) as data:
        z = {k: data[k] for k in data.files if k not in ("pos", "quat")}
    require(json.loads(str(z["case"])) == dict(case, boot=True), "plan/record mismatch")
    tag = _bind(case, checkpoints)
    n = _timeline(z, case, plan_pin, WEIGHTS[tag])
    require(case["gen2_carry"]["certificate"]["model_sha256"] ==
            runtime["model"]["robot.physics.urdf"]["sha256"]
            and case["arm_certificate"]["arm_hash"] == runtime["model"]["arm.physics.urdf"]["sha256"],
            "wrong physical base assembly")
    ticks = np.array([int(r["tick"]) for r, _ in entries])
    w = upper(z, case, ticks, 1)[0]
    coarse = upper(z, case, ticks, 2)[0]
    labels = phases(dict(case, switch=case.get("switch", [])), n)
    queries = [_query(z, case, row, w[i], coarse[i], labels) for i, row in enumerate(entries)]
    rel = checkpoints[tag][0]
    single = dict(case, robust=dict(case["robust"], path=str(replay_base/rel)))
    plan = encode([single])
    details = dict(sha256=pin, relative_path=path, name=case["name"], scene=case["scene"],
                   original_case_sha256=digest(encode(case)), split=case["split"],
                   checkpoint=tag, actor_sha256=WEIGHTS[tag], ticks=n, prep_ticks=180,
                   mounted_urdf_sha256=str(z["held_model"]), total_mass_kg=float(z["domain_mass"]),
                   payload_kg=float(first["mass_kg"]), arm_path_sha256=case["gen2_carry"]["certificate"]["path_sha256"],
                   physical_surface=case["gen2_surface"], trajectory_sha256=prefix_digest(z, n),
                   diagnostic_plan_sha256=digest(plan), ranks=[q["rank"] for q in queries])
    return details, queries, plan


def catalog(base, payload, replay_base):
    """Return the verified index and the exact bytes needed for each replay plan."""
    require(replay_base.is_absolute() and ".." not in replay_base.parts, "use absolute replay base")
    groups = _inventory()
    manifests = _manifests(base, groups)
    checkpoints = {tag: _checkpoint(base, tag) for tag in WEIGHTS}
    common = next(iter(manifests.values()))
    inputs = common["inputs"]
    shared = _common(payload, inputs)
    files, panels, records, anchors = {}, {}, {}, []
    for job, group in groups.items():
        m = manifests[job]
        key = job.name.removeprefix("jobs-")
        require(all(m["inputs"][k] == inputs[k] for k in shared), "mixed physical inputs")
        cases, raw, engine = _panel(base, job, m, checkpoints)
        files["panels/"+key+".json"] = raw
        panels[key] = dict(plan_sha256=digest(raw), plan_rows=len(cases), engine_sha256=engine,
                           image=m["executor"]["configured_sim_image"], gpu=m["executor"]["gpu_uuid"],
                           **_worker(m["inputs"]))
        by_name = {c["name"]+".npz": c for c in cases}
        for name, entries in group.items():
            require(name in by_name, "missing registered case")
            row, queries, plan = _source(base, checkpoints, replay_base, inputs, by_name[name],
                                         entries, digest(raw))
            require(row["sha256"] not in records, "duplicated original")
            records[row["sha256"]] = dict(row, panel=key)
            for q in queries:
                filename = f"plans/{q['rank']:03d}.json"
                files[filename] = plan
                anchors.append(dict(q, diagnostic_plan=filename))
    anchors.sort(key=lambda q: q["rank"])
    ticks = sum(r["ticks"] for r in records.values())
    pilot = [q for q in anchors if q["rank"] in PILOT]
    require(len(records) == 40 and ticks == 32309 and len(anchors) == 96
            and len({q["source_sha256"] for q in pilot}) == 12, "incomplete fixed query set")
    sim = inputs["sim_source"]
    solver = {k: sim["elesim_sim/robot/go2/"+k]["sha256"] for k in ("pympc_jax.py", "pympc_solver.py")}
    report = dict(schema=1, inventory=INVENTORY, anchors=ANCHORS, manifests=MANIFESTS,
                  verified_public_inputs=True, physics_replayed=False, teacher_solved=False,
                  training_authorized=False, promote=False, replay_base=str(replay_base),
                  payload_files_checked=sum(len(inputs[k]) for k in TREES), common=shared,
                  engine_inputs_required=inputs["engine"], config_sha256=inputs["sim_yaml"]["."]["sha256"],
                  solver_files=solver, original=dict(path="D2", solver_calls=0, dt=.01, substeps=4),
                  # Fixed original YAML and the proposal are intentionally separate.
                  yaml_mpc=dict(backend="jax_mppi", samples=4096, iterations=4, seed=42, friction=.55),
                  proposed_mppi=dict(horizon=12, dt=.02, samples_iterations=[[4096, 2], [32768, 8]]),
                  checkpoint_paths={k: str(v[0]) for k, v in checkpoints.items()},
                  counts=dict(panels=len(panels), originals=len(records), ticks=ticks, queries=len(anchors),
                              pilot_replans=sum(q["replans"] for q in pilot),
                              all_replans=sum(q["replans"] for q in anchors)),
                  initial=[5, 2, 24], pilot=PILOT, panels=panels, sources=records, queries=anchors)
    return report, files


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--payload", type=Path, help="Original payload data to verify by digest")
    parser.add_argument("--replay-base", type=Path, help="Checkpoint root for per-rank diagnostic plans")
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    if args.out.exists():
        parser.error("refusing to overwrite prior evidence")
    report, files = catalog(base, args.payload or base/PAYLOAD, args.replay_base or base)
    args.out.mkdir(parents=True, exist_ok=False)
    for relative, raw in files.items():
        dest = args.out/relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(raw)
    # The summary is the completion marker and must be last.
    data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode()
    tmp = args.out/"catalog.part"
    tmp.write_bytes(data)
    tmp.rename(args.out/"catalog.json")
    print(json.dumps(dict(report["counts"], catalog_sha256=digest(data), physics_replayed=False)))


if __name__ == "__main__":
    # Use checkout modules only. Never import code from a generated snapshot.
    sys.path.insert(0, str(ROOT/"payload/runtime/docker/sim/app"))
    main()
