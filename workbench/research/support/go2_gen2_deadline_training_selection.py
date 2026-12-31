"""Re-score the predeclared 16-case development screen from receipts on either host.

This module cannot score a protected trial or issue a deployment approval.
Incomplete and failed acquisitions are reported separately from policy losses.
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

import numpy as np

from ..analysis import go2_gen2_deadline_map as judge
from ..experiments.go2_gen2_deadline_contract import ANCHOR, KEYS, MASK, SEEDS, UPDATES, V10, digest
from . import go2_gen2_deadline_training as train
from . import go2_gen2_deadline_training_screen as screen
from .go2_gen2_deadline_selection import SCREEN
from .go2_gen2_deadline_training_protected import EXPOSED, exclusions, _identity, _json
from .go2_gen2_stage_two_dispatch import GPUS, IMAGE


# Both independent legacy roles have this executable inventory once their
# per-candidate literal is removed. Child staging must preserve that inventory.
BASELINE_CODE = "a9d7d55a9c8165d518ff03dffeb1be24ddf3c44580e83056672843382f7955d4"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def pin(path):
    require(path.is_file() and not path.is_symlink(), "missing direct input "+str(path))
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return _json(path, pin(path))


def _part(base, key):
    require(isinstance(key,str) and re.fullmatch(r"[a-zA-Z0-9_-]+",key), "invalid study component")
    return base/key


def _first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def _delta(a, b, start=0):
    n = min(len(a),len(b))
    return _first((a[:n, start:] != b[:n, start:]).any(1))


def chronology(reference, candidate):
    """Rows[k] is the issuing state. Only rows[k+1:] can evidence its physical effect."""
    wa, wb = reference["write"], candidate["write"]
    ra, rb = reference["rows"], candidate["rows"]
    ta, tb = reference["robust_targets"], candidate["robust_targets"]
    change = _delta(wa,wb,7)
    response = _delta(ra[:,1:56],rb[:,1:56])
    offset = _delta(ta[:,14:26],tb[:,14:26])
    ticks = min(len(wa),len(wb))
    require(ticks > 0 and np.array_equal(ra[:ticks,56:],rb[:ticks,56:]),
            "different external command chronology")
    # A change in the side input, sensor sample or solver branch can also
    # produce a motor difference. Exclude that explanation through the first
    # different write. The k-th reaction and encoders follow the k-th write.
    end = ticks if change is None else change+1
    for key in ("arm_target", "robust_feedback", "robust_phase", "rl_sensors", "gen2_material",
                "arm_measured", "gen2_reaction"):
        count = end-int(change is not None and key in ("arm_measured", "gen2_reaction"))
        require(np.array_equal(reference[key][:count],candidate[key][:count]),
                "different feedback prefix "+key)
    require(np.array_equal(wa[:end,:7],wb[:end,:7])
            and np.array_equal(ta[:end,26:38],tb[:end,26:38]),
            "pre-correction writer or baseline mismatch")
    if change is None:
        require(response is None and len(wa) == len(wb), "state change without different actuation")
        return dict(applied=False, observed=False, correction_tick=offset, motor_tick=None,
                    response_tick=None, peak_actuation=0.)
    k = change
    require((response is None or response > k) and offset is not None and offset <= k
            and np.any(ta[k,38:] != tb[k,38:]),
            "unattributed motor or pre-correction state mismatch")
    return dict(applied=True, observed=response is not None, correction_tick=offset, motor_tick=k,
                response_tick=response, position_mode=bool(wa[k,1]),
                peak_actuation=float(np.max(abs(wa[k,7:]-wb[k,7:]))),
                first_load_tick=_delta(ra[:,10:14],rb[:,10:14]),
                first_body_tick=_delta(ra[:,1:7],rb[:,1:7]))


def _source(folder):
    index = _json(folder/"screen.json",SCREEN)
    splits = _json(folder/"splits.json",index["inventory"])
    require(index["blocked"] == screen.SPLITS and index["inputs"] == screen.INDEX
            and train.validate_splits(splits) == index["counts"]
            and digest({k:splits[k] for k in ("training","public")}) == screen.SPLITS,
            "changed public exclusion ledger")
    cases = {}
    for group in ("pulse","restart"):
        rows = _json(folder/f"{group}.json",index["panels"][group])
        require(len(rows) == len(KEYS) and {c["key"] for c in rows} == set(KEYS),
                "incomplete registered directions")
        for c in rows:
            require(c["split"] == "screen" and c["deadline_trial"]["group"] == group
                    and _identity(c) == c["scene"], "different public input")
            cases[c["scene"]] = c
    require(sorted(cases) == splits["selection"]["scene"]
            and sorted(train.family(c) for c in cases.values()) == splits["selection"]["family"],
            "different screening families")
    return cases


def _tag(row, pins, seed):
    spec = row["robust"]
    route = Path(spec["path"])
    match = re.fullmatch(r"(dr|nom)(22610[12])-v(\d+)\.npz",route.name)
    require(route.is_absolute() and match and int(match[2]) == seed, "unregistered checkpoint")
    generation = int(match[3])
    legacy, off = "deadline" not in spec, row.get("ablate") == "off"
    if generation == 10:
        require(match[1] == "dr" and spec["sha256"] == V10[seed] and not (legacy and off),
                "different initial parent")
        name = "legacy" if legacy else "off" if off else "parent"
    else:
        require(generation == 16 and not legacy and not off, "expected a paired six-update child")
        name = match[1]
    binding = pins["roles"]["actor" if name == "parent" else name] if "roles" in pins else pins
    fields = {"mode","path","sha256"}
    if not legacy:
        frozen = np.asarray(spec["anchor"],dtype="<f8")
        require(spec["deadline"] == MASK and frozen.shape == (30,)
                and sha256(frozen.tobytes()).hexdigest() == ANCHOR[seed], "different frozen row")
        fields.update(("anchor","deadline"))
    require(set(spec) == fields and spec["mode"] == "gen2" and binding["actor"] == spec["sha256"]
            and binding["seed"] == seed and binding["legacy"] == legacy
            and binding.get("ablate") == row.get("ablate"), "different screening role")
    return name, generation


def _check_code(source, role):
    # Signed inventories differ by candidate. Compare the executable code,
    # retaining every verification hook and removing only the bound literal.
    modules = role["modules"].copy()
    for name, signature in modules.items():
        require(Path(name).name == name and pin(source/"worker"/name) == signature,
                "different screening module "+name)
    name = "go2_gen2_phase_worker.py"
    raw = (source/"worker"/name).read_text()
    lines = [line for line in raw.splitlines() if line.startswith("FROZEN = ")]
    require(len(lines) == 1, "unbound role verifier")
    import ast
    require(ast.literal_eval(lines[0].split(" = ",1)[1]) == role["pins"], "different embedded role")
    modules[name] = sha256(raw.replace(lines[0], "FROZEN = None").encode()).hexdigest()
    return digest(modules)


def _records(kit, top, source_rows, stand):
    cfg = read(kit/"registration.json")
    seed = cfg["seed"]
    require(seed in SEEDS and cfg["board"] in (1,2)
            and 1 <= len(cfg["groups"]) <= 2 and len(set(cfg["groups"].values())) == len(cfg["groups"])
            and set(cfg["groups"].values()) <= {"pulse","restart"}, "invalid study layout")
    core = _part(kit.parent,cfg["core"])
    require(pin(core/"stage.sha256") == cfg["source"], "different stage inventory")
    source = _part(core,cfg["tag"])
    role = _json(source/"role.json",cfg["role"])
    pins = role["pins"]
    require(role["registration"] == SCREEN and pins["split"] == "screen"
            and read(kit/"modules.json") == role["modules"], "different public screen")
    code = _check_code(source,role)
    require(code == BASELINE_CODE, "unregistered screen controller")
    collected = read(kit/"collected.json")
    require(set(collected["acquired"]) == set(cfg["groups"]) and not collected["promote"],
            "missing registered collection")
    for job, group in cfg["groups"].items():
        plan = _part(top,job)/"plans/d2.json"
        auth = read(kit/f"{job}.auth.json")
        plan_pin = pin(plan)
        require(auth["trial"] == job and GPUS.get(auth["gpu_uuid"]) == cfg["board"]
                and auth["image"] == IMAGE and auth["role"] == cfg["role"]
                and auth["cases"] == plan_pin == pin(source/"plans"/f"{group}.json")
                and plan_pin in pins["panels"], "changed acquisition plan")
        rows = read(plan)
        require(len(rows) == len(KEYS)*len(pins.get("roles",{"single":None}))
                and all(digest(c) in pins["rows"] for c in rows), "wrong group size or binding")
        results = top/("jobs-"+job)/"optimized/work/trials"
        engine = read(results/"engine.json")
        require(judge.NATIVE in engine.values(), "different native extension")
        acquisition = collected["acquired"][job]
        receipt = _json(results/"receipt.json",acquisition["receipt"])
        files = receipt["files"]
        require(receipt["accepted"] and len(files) == len(rows) == acquisition["count"]
                and {p.name for p in (results/"results").glob("*.npz")}
                == set(files) == {c["name"]+".npz" for c in rows}, "wrong result inventory")
        signature = digest([auth["image"],auth["gpu_uuid"],engine,code,judge.STAND])
        for entry in rows:
            label, generation = _tag(entry,pins,seed)
            expected = source_rows[entry["scene"]]
            role_name = "actor" if label == "parent" else label
            name = (role_name+"-" if "roles" in pins else "")+expected["name"]
            case = dict(expected, name=name, robust=entry["robust"])
            if label == "off":
                case["ablate"] = "off"
            actor = Path(entry["robust"]["path"])
            require(expected["deadline_trial"]["group"] == group and case == entry
                    and auth["parents"][actor.stem.replace("-","_")] == str(actor),
                    "different screening donor, path or paired clock")
            path = results/"results"/(name+".npz")
            require(pin(path) == files[path.name], "different physical trace")
            case["boot"] = True
            with np.load(path,allow_pickle=False) as z:
                require(str(z["plan_hash"]) == plan_pin and json.loads(str(z["case"])) == case
                        and int(z["rl_updates"]) == generation, "changed effective case")
                record = judge.score(case,z,stand)
            item = dict(record, evidence=dict(job=job, name=name, file=files[path.name],
                                             plan=plan_pin, receipt=acquisition["receipt"], code=code,
                                             gpu=auth["gpu_uuid"], environment=signature),
                        group=group, family=train.family(expected))
            yield seed, label, item, path


def _settled(record):
    final = record["stop"]["functional"]
    return 301-final["tail"] if final["ok"] else None


def _paired(before, after, effect):
    """Report control wins and losses one physical scene at a time."""
    require(before.keys() == after.keys() == effect.keys(), "incomplete paired screen")
    wins, losses, same, neither = [], [], [], []
    changes, shifts = {}, []
    for scene,a in before.items():
        b = after[scene]
        require(a["evidence"]["environment"] == b["evidence"]["environment"]
                and a["key"] == b["key"] and a["family"] == b["family"], "different paired physics")
        bucket = (same if b["passed"] else losses) if a["passed"] else (wins if b["passed"] else neither)
        bucket.append(scene)
        item = dict(effect[scene])
        if a["passed"] and b["passed"]:
            item.update(tracking_pp=b["tracking"]["max_error_pp"]-a["tracking"]["max_error_pp"],
                        support_loss_ticks=b["stop"]["support_loss"]["ticks"]-a["stop"]["support_loss"]["ticks"],
                        rear_unloaded_ticks=b["clearance"]["longest_rear_unloaded_ticks"]-
                                            a["clearance"]["longest_rear_unloaded_ticks"],
                        settling_ticks=_settled(b)-_settled(a))
            shifts.append(item["settling_ticks"])
        changes[scene] = item
    median_shift = median(shifts) if shifts else None
    continuous = (len(same) == 16 and median_shift <= -1
                  and max(map(_settled,after.values())) <= max(map(_settled,before.values()))
                  and all(r["precise_stand"] for r in after.values()))
    observed = [scene for scene,item in effect.items() if item["observed"]]
    delivered = all(s in observed for s in wins) if wins else bool(observed)
    return dict(recovered=wins, lost=losses, both_passed=same, both_failed=neither,
                median_settling_delta=median_shift, continuous=continuous, delivered=delivered,
                evidence=changes, improvement=bool(not losses and delivered and (wins or continuous)))


def _summary(rows):
    require(len(rows) <= 16, "wrong denominator")
    stats = {k:sum(bool(c[k]) for c in rows.values()) for k in
             ("balance","stand","command","passed","precise_stand","observed")}
    hard = (stats["balance"] < len(rows) or stats["stand"] < len(rows)
            or stats["command"]+16-len(rows) < 15)
    gate = len(rows) == 16 and not hard and stats["observed"] == 16 and stats["passed"] >= 15
    return dict(stats, planned=16, measured=len(rows), remaining=16-len(rows),
                impossible=hard, eligible=gate)


def _chain(folders, seed, results):
    """No nominal/DR training claim is inferred from a checkpoint filename."""
    if not folders:
        return False
    parents = {tag+str(seed):V10[seed] for tag in ("dr","nom")}
    require(len(folders) == 6, "unverified block length")
    for u, folder in enumerate(folders):
        proof = read(folder/"paired.json")
        require(proof["seed"] == seed and proof["update"] == u and proof["actors"].keys() == parents.keys(),
                "nonconsecutive training update")
        for tag, record in proof["actors"].items():
            replay = read(folder/f"{tag}.replay.json")
            require(replay["update_reproduced"] and replay["branch"] == tag
                    and replay["generation"] == u+11 and record["parent"] == parents[tag]
                    and replay.get("from_sha256",replay.get("before")) == parents[tag]
                    and replay["steps"] == record["steps"] == UPDATES[u].budget
                    and record["pin"] == replay.get("to_sha256",replay.get("after")),
                    "missing paired training recovery")
            parents[tag] = record["pin"]
    for name in ("dr","nom"):
        require({r["checkpoint"] for r in results[name].values()} == {parents[name+str(seed)]},
                "different evaluated child")
    return True


def _evaluate(rows, paths, seed, chain):
    summaries = {role:_summary(group) for role,group in rows.items()}
    pairs, parity_rows = {}, {}
    if "legacy" in rows and "parent" in rows:
        for scene in sorted(rows["legacy"].keys() & rows["parent"].keys()):
            a, b = (rows[name][scene] for name in ("legacy","parent"))
            require(a["evidence"]["environment"] == b["evidence"]["environment"], "different v10 engines")
            with np.load(paths["legacy"][scene],allow_pickle=False) as old, \
                    np.load(paths["parent"][scene],allow_pickle=False) as current:
                parity_rows[scene] = screen.parity(old,current)
    if "dr" in rows:
        for name in ("off","parent","nom"):
            if name not in rows:
                continue
            shared = rows["dr"].keys() & rows[name].keys()
            if not shared:
                continue
            effect = {}
            for scene in sorted(shared):
                with np.load(paths[name][scene],allow_pickle=False) as left, \
                        np.load(paths["dr"][scene],allow_pickle=False) as right:
                    effect[scene] = chronology(left,right)
            pairs[name] = _paired({s:rows[name][s] for s in effect},{s:rows["dr"][s] for s in effect},effect)
    complete = (len(parity_rows) == 16 and all(summaries.get(k,{}).get("measured") == 16
                for k in ("off","dr","parent","nom")))
    verified = complete and _chain(chain,seed,rows)
    lost = any(pairs.get(k,{}).get("lost") for k in ("off","parent"))
    impossible = bool(summaries.get("dr",{}).get("impossible") or lost)
    gate = bool(complete and summaries["dr"]["eligible"] and not lost)
    # A changed learned write followed by a physical response is the criterion
    # for levels 1-5. A comparative gain over nominal is a separate question.
    learned = bool(gate and verified and pairs["off"]["delivered"] and pairs["parent"]["delivered"])
    comparative = bool(learned and pairs["off"]["improvement"] and pairs["nom"]["improvement"])
    return dict(seed=seed, summary=summaries, comparisons=pairs, parity=parity_rows,
                complete=complete, impossible=impossible, screen_pass=gate,
                training_budget_verified=verified, comparative_gain=comparative,
                paired_learning_evidence=learned, records=rows)


def assess(kits, *, source, top, stand_path=judge.STAND_FILE, chains=None, ledger=None):
    require(kits, "no registered development acquisition")
    require(pin(stand_path) == judge.STAND, "different calibrated Stand")
    source_rows = _source(source)
    ledger = ledger if ledger is not None else source.parent/"v2-physical997/splits.json"
    exposed = _json(ledger,EXPOSED)
    counts = exclusions(exposed)
    require(exposed["selection"] == read(source/"splits.json")["selection"], "changed development cohort")
    scores, paths = defaultdict(lambda:defaultdict(dict)), defaultdict(lambda:defaultdict(dict))
    with np.load(stand_path,allow_pickle=False) as z:
        stand = dict(z)
    for kit in kits:
        for seed, label, item, path in _records(kit,top,source_rows,stand):
            scene = item["scene"]
            require(scene not in scores[seed][label], "duplicate evaluated actor and physical scene")
            scores[seed][label][scene] = item
            paths[seed][label][scene] = path
    results = {s:_evaluate(rows, paths[s], s, (chains or {}).get(s,())) for s,rows in scores.items()}
    return dict(study="16-case public development only", promote=False, sealed=False,
                scorer_sha256=pin(Path(judge.__file__)), registration=SCREEN, results=results,
                exclusion_sha256=EXPOSED, counts=counts,
                both_screens_pass=all(results.get(s,{}).get("screen_pass",False) for s in SEEDS),
                both_paired_evidence=all(results.get(s,{}).get("paired_learning_evidence",False) for s in SEEDS))


def main():
    cli = ArgumentParser()
    cli.add_argument("kits",nargs="+",type=Path)
    cli.add_argument("--source",required=True,type=Path)
    cli.add_argument("--top",required=True,type=Path)
    cli.add_argument("--stand",default=judge.STAND_FILE,type=Path)
    cli.add_argument("--ledger",type=Path)
    cli.add_argument("--chain",action="append",nargs=6,type=Path,default=[])
    args = cli.parse_args()
    chains = {read(paths[0]/"paired.json")["seed"]:paths for paths in args.chain}
    require(len(chains) == len(args.chain), "duplicate update chain")
    report = assess(args.kits,source=args.source,top=args.top,stand_path=args.stand,
                    chains=chains,ledger=args.ledger)
    print(json.dumps(report,sort_keys=True,allow_nan=False,default=lambda x:x.tolist()))


if __name__ == "__main__":
    main()
