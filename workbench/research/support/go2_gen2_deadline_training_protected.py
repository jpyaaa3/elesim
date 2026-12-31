"""Run in the independent evaluation process, never on the training queue.

There is no implicit random draw at import or in estimate(). A dedicated
scorer must supply its private entropy and its own directory. The only public
pre-freeze result of seal() is a count, time budget and commitment. The scorer
must keep that directory and all detailed logs private through candidate freeze.
"""
from collections import defaultdict
from ast import literal_eval
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from random import Random

from ..experiments import go2_gen2_deadline_training_eval as evaluation
from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_gen2_deadline_contract import KEYS
from ..experiments.go2_gen2_mixed_terrain import checked, profile
from ..experiments.go2_gen2_mixed_terrain_impacts import REGIONS, _profile
from . import go2_gen2_deadline_training as train
from .go2_gen2_surface_plan import _plane


CELLS = ("load", "abrupt", "floor", "hit")
AXIS = {"WQ":"A", "SE":"A", "WE":"D", "SQ":"D", "AQ":"S", "DE":"S", "AE":"W", "DQ":"W"}
KINDS = ("climb", "undulation", "descent", "undulation")
DONORS = "034349e3b6c237ca1a5722a265754d84e0b89b48bdb4b98db0a0f64599d98eb9"
EXPOSED = "d6f08a7b09070732f37215d1e20e4f75b6abc48a6a7e94d082c436bfa476c1e7"
BASELINES = {
    226101:"e629b94397d0761d1b142eb287cdcecda04a9fd92667c89f97ff9432868a292d",
    226102:"2e17286a64b2ea7f47d484f798b5006731051e415c02ecd98da369eb2a1d1e77",
}


def estimate(boots=216, *, ticks=None):
    """Deterministic conservative ceiling until the isolated plan is sealed."""
    if ticks is None:
        # 16 full restarts, at most 210 + 220 + 230 active/hold ticks.
        ticks = 176*817 + 16*960 + 24*3300 + 2*sum(range(24))
    if (type(boots) is not int or not 1 <= boots <= 216 or type(ticks) is not int or ticks <= 0):
        raise ValueError("invalid scorer budget")
    return dict(short=192, long=24, simultaneous=16, runs=216, ticks=ticks, boots=boots,
                budget_s=ceil(1.25*(190*boots + 5*216 + .022*ticks)))


def _json(path, expected):
    if not path.is_file() or path.is_symlink():
        raise ValueError("missing direct scorer input")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("wrong scorer source hash")
    return json.loads(data)


def _donors(root, index_pin):
    """Pin all actuator paths, assemblies and drive defaults before any draw."""
    root = Path(root)
    index = _json(root/"inputs.json", index_pin)
    result = {}
    for seed in train.SEEDS:
        for mode, update in (("bare", 0), ("G", 2), ("H", 3)):
            name = f"{seed}-{train.UPDATES[update].name}.json"
            rows = _json(root/name, index[name])
            train._validate(seed, update, rows, ())
            if {r["key"] for r in rows} != set(KEYS):
                raise ValueError("missing preapproved direction")
            result[seed,mode] = {r["key"]: r for r in rows}
    return result


def _mode(group, rep):
    # Only G has a certified 4-axis arm. H must remain on its approved rail.
    if group == "load":
        return ("G", "H")[rep % 2]
    if group == "abrupt":
        return ("H", "bare", "G", "H", "G", "bare")[rep]
    if group == "hit":
        return ("G", "G", "H", "G", "H", "G")[rep]
    return "bare"


def _slots():
    """Fixed counts and immutable assembly partition, independent of scorer entropy."""
    for i, key in enumerate(KEYS):
        for group in (*CELLS, "long"):
            for rep in range(3 if group == "long" else 6):
                mode, seed = _mode(group, rep), train.SEEDS[(i+rep//2) % 2]
                yield key, group, rep, mode, seed


def _course_id(key, group, rep):
    if (group == "floor" and rep < 4) or (group == "hit" and rep < 2):
        return AXIS[key], KINDS[rep]
    return None


def projection():
    """Aggregate boot budget without constructing any individual held-out input."""
    sizes = defaultdict(int)
    for key, group, rep, mode, seed in _slots():
        sizes[(group == "long", mode, seed if mode != "bare" else None,
               _course_id(key,group,rep), group == "hit")] += 1
    boots = sum(ceil(n/(12 if k[0] else 24)) for k,n in sizes.items())
    return estimate(boots)


def checked_projection(root):
    """Check public carrier compatibility without drawing or opening a test."""
    donors = _donors(root, DONORS)
    groups = defaultdict(list)
    for key, group, rep, mode, seed in _slots():
        donor = donors[seed, mode][key]
        assembly = None if mode == "bare" else donor["gen2_carry"]["expected"]["model_sha256"]
        plant = (group == "long", assembly, _course_id(key, group, rep), group == "hit")
        groups[plant].append(donor)
    boots = 0
    for (long, assembly, *_), rows in groups.items():
        limit = 12 if long else 24
        for i in range(0, len(rows), limit):
            batch = rows[i:i+limit]
            if assembly is not None:
                evaluation.carry.common_plant(batch)
            elif any("gen2_carry" in row for row in batch):
                raise ValueError("unexpected loaded donor")
            boots += 1
    if estimate(boots) != projection():
        raise ValueError("public assembly partition changed")
    return estimate(boots)


def _material(source, rng, force_boundary):
    key = source["key"]
    if not force_boundary and rng.randrange(2):
        mu = rng.choice((rng.uniform(.65, .74), rng.uniform(.86, .95)))
        return dict(before=mu, after=mu, normal=[1., 0.], offset_m=0.)
    before, after = rng.sample([rng.uniform(.65, .71), rng.uniform(.89, .95)], 2)
    normal, offset = _plane(key, 300, rng)
    return dict(before=before, after=after, normal=normal, offset_m=offset)


def _commands(source, group, rep, phase, rng):
    """Use an additional static dwell only after the complete donor stroke."""
    key = source["key"]

    def other(current):
        return rng.choice([k for k in KEYS if k != current])

    def change(tick, k):
        return [tick, velocity(k).tolist()]

    n = max(source["n"], 480) if _mode(group, rep) == "bare" else source["n"]
    second = other(key)
    if group == "long":
        # At 100 Hz the 24 nominal phases span 48 ticks. All commands
        # remain non-zero through the first 30 s. Actual gait phase needs
        # a second, measured post-run check before claiming full coverage.
        events, current = [], key
        for base in range(300, 3000, 300):
            current = other(current)
            events.append(change(base+rng.randint(-55,55), current))
        return dict(n=3000+2*phase, switch=events)
    if group == "abrupt":
        if rep < 2:
            stop = 2*rng.randint(75,105)
            return dict(n=stop+220+rng.randint(165,230), gen2_restart="stand",
                        switch=[[stop,[0., 0., 0.]], change(stop+220, second)])
        # A direct reversal of one axis, with or without a short pulse.
        translated = {"W":"S", "S":"W", "A":"D", "D":"A"}[key[0]] + key[1]
        yaw = key[0]+("Q" if key[1] == "E" else "E")
        second = (translated, yaw)[rep % 2]
        tick = rng.randint(104, 189)
        dwell = 28 if rep < 4 else rng.randint(80, 138)
        return dict(n=n, switch=[change(tick, second), change(tick+dwell, other(second))])
    if group == "floor" or (group == "hit" and rep < 2):
        # Reserve at least 3 seconds to traverse the surveyed approach.
        return dict(n=n, switch=[change(rng.randint(300, n-125), second)])
    tick = rng.randint(95, 183)
    return dict(n=n, switch=[change(tick, second), change(tick+rng.randint(95,155), other(second))])


def _draw(source, group, rep, phase, profiles, rng):
    changed = _commands(source, group, rep, phase, rng)
    key = source["key"]
    row = dict(source, **changed, split="practical", name=f"practical-{key}-{group}-{rep}",
               gen2_surface=_material(source, rng, group in ("floor","hit")))
    course = _course_id(key, group, rep)
    if course:
        row["gen2_terrain"] = profiles[course]
        checked(row)
    if group == "hit":
        i = KEYS.index(key)
        row["gen2_impacts"] = _profile(row, REGIONS[(i+rep) % 6], (i+rep) % 4,
                                      rng.getrandbits(128), upper=i == rep)
    row["deadline_trial"] = dict(donor=train.digest(source), group=group, rep=rep,
                                 nominal_phase=phase,
                                 source={k:source[k] for k in evaluation.CHANGED if k in source})
    if evaluation.original(row) != source:
        raise ValueError("unrecoverable protected donor")
    return row


def _identity(row):
    # A wrapped evaluation changes the drive, not the approved arm samples.
    # Reconstruct those samples from the approved donor before hashing them.
    if "gen2_brake_sweep" not in row:
        return train.physical_id(row)
    q = evaluation._targets(evaluation.original(row))
    physical = dict(row, gen2_probe=dict(row["gen2_probe"], q=q))
    del physical["gen2_brake_sweep"]
    if len(q) > row["n"]:
        physical.update(n=len(q), switch=[*row["switch"], [row["n"],[0.,0.,0.]]])
    return train.physical_id(physical)


def _plans(donors, rng, excluded):
    profiles = {}
    for axis in "WSAD":
        for kind in ("climb", "descent", "undulation"):
            strength = rng.uniform(5.,10.) if kind == "undulation" else rng.uniform(1.,2.)
            profiles[axis,kind] = profile(kind, axis, strength, start=.35, ease=.15, core=.60)
    phases = rng.sample(range(24), k=24)
    scenes, families, groups = set(), set(), defaultdict(list)
    for key, group, rep, mode, seed in _slots():
        long = group == "long"
        donor = donors[seed,mode][key]
        phase = phases.pop() if long else None
        # The physical donor and slot stay fixed. Redraw only for
        # pre-exposure collisions, before any candidate is attached.
        for _ in range(256):
            row = _draw(donor, group, rep, phase, profiles, rng)
            family = train.family(row)
            if family in families or family in excluded:
                continue
            scene = _identity(row)
            if scene in scenes or scene in excluded:
                continue
            row["scene"] = scene
            scenes.add(scene)
            families.add(family)
            break
        else:
            raise ValueError("unable to separate all protected families")
        assembly = row.get("gen2_carry", {}).get("expected", {}).get("model_sha256")
        plant = (long, assembly, train.digest(row.get("gen2_terrain")), "gen2_impacts" in row)
        groups[plant].append(row)
    if phases or len(scenes) != 216 or len(families) != 216:
        raise ValueError("incomplete practical exposure ledger")
    batches = []
    for (long, *_), rows in groups.items():
        limit = 12 if long else 24
        batches.extend(rows[i:i+limit] for i in range(0,len(rows),limit))
    return batches, dict(scene=sorted(scenes), family=sorted(families))


def exclusions(inventories):
    """Require the full post-diagnostic ledger, including the WE family transfer.

    Additional development sets have their own names. Neither moving a case
    to a different set nor omitting the entire screen can clear exposure.
    """
    required = ("training", "public", "selection")
    if ("practical" in inventories or not set(required).issubset(inventories)
            or train.digest({k:inventories[k] for k in required}) != EXPOSED):
        raise ValueError("missing or changed post-transfer exclusions")
    return train.validate_splits(inventories)


def seal(root, index_pin, inventories, private_dir, entropy):
    """Scorer only. Return counts and hash, never a sampled input or per-case score."""
    if not isinstance(entropy, bytes) or len(entropy) < 32 or index_pin != DONORS:
        raise ValueError("missing private study context")
    exclusions(inventories)
    excluded = {x for v in inventories.values() for group in v.values() for x in group}
    root = Path(root)
    private_dir = Path(private_dir)
    private_dir.mkdir(mode=0o700, exist_ok=False)
    batches, ledger = _plans(_donors(root,index_pin), Random(entropy), excluded)
    train.validate_splits(dict(inventories, practical=ledger))
    paths = {f"panel-{i:03d}.json":train._save(private_dir/f"panel-{i:03d}.json", batch)
             for i, batch in enumerate(batches)}
    ticks = sum(r["n"]+r["tail"] for batch in batches for r in batch)
    budget = estimate(len(batches), ticks=ticks)
    commitment = train._save(private_dir/"registration.json", dict(
        panels=paths, ledger=ledger, budget=budget, donor_index=index_pin,
        blocked=train.digest(inventories), entropy_commitment=sha256(entropy).hexdigest()))
    return dict(budget, commitment=commitment)


def activate(parent, private_dir, receipt, *, checkpoint, pin, seed, template=None):
    """Scorer only. Bind the immutable one-candidate freeze before opening any input."""
    from .go2_gen2_deadline_bundle import write
    root = Path(private_dir)
    if root.is_symlink() or (root.stat().st_mode & 0o077):
        raise ValueError("private scorer directory required")
    spec = evaluation.bind(checkpoint, pin, seed)
    train._save(root/"frozen.json", dict(actor=pin, seed=seed, receipt=receipt))
    registry = _json(root/"registration.json", receipt["commitment"])
    if dict(registry["budget"], commitment=receipt["commitment"]) != receipt:
        raise ValueError("changed sealed budget")
    pins = dict(panels=[], rows=[], actor=pin, seed=seed)
    output = root/"frozen"
    for name, expected in registry["panels"].items():
        batch = [dict(row, robust=spec) for row in _json(root/name, expected)]
        pins["panels"].append(write(output/"plans"/name, batch))
        pins["rows"].extend(map(train.digest, batch))
    if len(set(pins["rows"])) != 216:
        raise ValueError("incomplete frozen score set")
    stage(parent, output, pins, template=template)
    return output


def _frozen_sources(template, pins):
    """Read pinned code bytes only. Change only the bound allowlist literal."""
    folder = Path(template)
    roles = list(pins["roles"].values()) if "roles" in pins else [pins]
    seed, = {r["seed"] for r in roles}
    if folder.is_symlink() or folder.name != "worker" or seed not in BASELINES:
        raise ValueError("expected a registered v10 worker template")
    role = _json(folder.parent/"role.json", BASELINES[seed])
    sources = {}
    for name, expected in role["modules"].items():
        path = folder/name
        if path.name != name or not path.is_file() or path.is_symlink():
            raise ValueError("missing worker template source "+name)
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError("changed worker template source "+name)
        sources[name] = raw
    name = "go2_gen2_phase_worker.py"
    raw = sources[name]
    old, = [line for line in raw.splitlines() if line.startswith(b"FROZEN = ")]
    if raw.count(old) != 1 or literal_eval(old.split(b" = ",1)[1].decode()) != role["pins"]:
        raise ValueError("different v10 binding")
    sources[name] = raw.replace(old, f"FROZEN = {pins!r}".encode())
    return sources


def stage(parent, output, pins, *, template=None):
    """Build an immutable inference directory for one verified evaluation role."""
    from .go2_gen2_deadline_bundle import ROOT, assemble, write
    output = Path(output)
    if template is not None:
        return {name:write(output/"worker"/name,raw)
                for name,raw in _frozen_sources(template,pins).items()}
    parent = Path(parent)
    sources = assemble(parent)
    for name in ("go2_robust_heading.py", "go2_robust_reserve_cases.py", "go2_gen2_restart_clock.py"):
        sources[name] = (ROOT/"experiments"/name).read_bytes()
    worker = (ROOT/"experiments/go2_gen2_deadline_training_eval.py").read_text()
    if worker.count("FROZEN = None") != 1:
        raise ValueError("changed evaluation binding")
    sources["go2_gen2_phase_worker.py"] = worker.replace("FROZEN = None", f"FROZEN = {pins!r}").encode()
    runner = (parent/"go2_gen2_run.py").read_text()
    marker = "    trials=json.loads(args.plan.read_text())"
    if runner.count(marker) != 1 or "from go2_gen2_phase_worker import assembly" not in runner:
        raise ValueError("changed evaluation staging parent")
    runner = runner.replace(marker, marker+"\n    from go2_gen2_phase_worker import check_panel\n    check_panel(trials)")
    sources["go2_gen2_run.py"] = runner.encode()
    for name in ("go2_gen2_physics.py", "go2_gen2_impact_trace.py"):
        source = (ROOT/"experiments"/name).read_text()
        before = "self.q=trajectory(case)" if name == "go2_gen2_physics.py" else "self.q = trajectory(case)"
        if source.count(before) != 1:
            raise ValueError("changed arm replay hook")
        indent = " "* (8 if name == "go2_gen2_physics.py" else 12)
        source = source.replace(before, "from go2_gen2_phase_worker import arm_targets\n"+indent+
                                "self.q = arm_targets(case)")
        sources[name] = source.encode()
    hashes = {}
    for name, raw in sources.items():
        compile(raw, name, "exec")
        hashes[name] = write(output/"worker"/name, raw)
    return hashes
