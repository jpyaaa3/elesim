"""Predeclare three independent PUBLIC screens on the demonstrated carrier range.

No actor, result file, private trial or simulator is read here. An old stress
mechanism is paired with a new combination in each direction. Exact replays of
the old incidents still belong to regression and never enter these denominators.
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from random import Random

import numpy as np

from ..analysis.go2_compound_score import commanded
from ..analysis.go2_gen2_disturbance import tracking_windows
from ..experiments import go2_gen2_deadline_training_eval as frozen
from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_gen2_deadline_contract import KEYS, digest
from ..experiments.go2_gen2_impact import REGIONS, parse_plan
from ..experiments.go2_gen2_mixed_terrain import checked, profile
from ..experiments.go2_gen2_mixed_terrain_impacts import _profile
from ..experiments.go2_gen2_surface import surface
from . import go2_gen2_deadline_training as train
from . import go2_gen2_deadline_training_protected as ledger
from .go2_gen2_surface_grip_practice import timed_path
from .go2_gen2_surface_plan import _plane


PUBLIC = {
    "m2": ("map977habrupt", "dabd2c24890bf6f2626e9d57515aac080cc4d06e2e5a7fa6e6d075bf660afb26"),
    "impact": ("map979hhit", "9e076b27b49ee5fb53bba5aa42218356af9729e2d76b7d9010f5ad600937fb64"),
    "terrain": ("map979hfloor", "aa4b744508617fb6850fb5b1f3c7b6c3a62766eb9cc2b23507044dbbaa0e009d"),
}
PILOTS = {
    "pilot972control": "eed35943133431ad38b64bca400ec306eb73b36173e958024c2b79ca2f428932",
    "pilot972overlap": "bccaea23433fa739f952d2a06630d4fd3caf540abb0c15b45a058b934b04fc49",
    "mix974climb": "36db65e92000f8ee52f19f4ec66e873a96190f536ec2333fdcb8872bb5908558",
    "mix974undulation": "f1edf6f181271df90caf4d8e5e82f5b53b4b65ce5d3116d2d85df38c2349ae4e",
}
VERSION = "qualification-1001"
PHASES = ("early_support", "outbound", "return", "brake")
MATES = dict(W="S", S="W", A="D", D="A", Q="E", E="Q")
GAPS = (
    ("G mass", "0.75 kg", "0.50 kg", "go2_gen2_surface_field_path._plant",
     "The certified training carrier accepts a point mass of at most 0.50 kg."),
    ("H mass", "1.50 kg", "1.00 kg", "go2_gen2_carry.validate",
     "The surface carrier limits H to 1 kg and requires a matching mass approval."),
    ("friction", "0.50..1.05", "0.65..0.95", "go2_gen2_surface.surface",
     "Stage three and four flags are exclusive. The loaded donor uses stage three."),
    ("G rate", "80%", "up to 65%", "go2_gen2_grip_sweep.envelope",
     "The certified four-axis out-and-back bounds analytic and sampled speed at 65%."),
    ("H motion", "80% and multiple axes", "rail only, up to 65%", "go2_gen2_surface_rail._travel",
     "Only a certified linear path is present. Its profile is limited to 65%."),
    ("impact direction", "horizontal and spherical extension", "horizontal",
     "go2_gen2_impact.Impact.forces", "Stage four requires zero vertical force."),
    ("handoff", "measured diagonal support change", "requested phase only",
     "go2_gen2_impact_panel._covers", "Measured support at each pulse requires a separate check."),
    ("250 g regression", "retention", "separate", "go2_gen2_carry.common_plant",
     "The 250 g assembly must be replayed separately under the same controller."),
)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _anchors(root, kind):
    """Pin historical input classes only. No outcomes are used to pick a row."""
    name, pin = PUBLIC[kind]
    panel = ledger._json(root/name/"plans/d2.json", pin)
    by_key = {}
    for a,b in zip(panel[::2], panel[1::2], strict=True):
        key = a["key"]
        _require(key not in by_key and a["scene"] == b["scene"] and key == b["key"]
                 and a["gen2_carry"]["expected"]["payload"]["mass_kg"] == 1.,
                 "expected matched H challenge inputs")
        by_key[key] = a
    _require(set(by_key) == set(KEYS), "missing earlier challenge direction")
    return by_key


def _extend_public(root,registry):
    """Existing pilot overlap is regression evidence. Never count it twice."""
    pilots = [r for name,pin in PILOTS.items() for r in ledger._json(root/name/"plans/d2.json",pin)]
    extra, overlap = {}, {}
    for kind, ids in train.inventory(pilots).items():
        seen = {x for record in registry.values() for x in record[kind]}
        extra[kind] = sorted(set(ids)-seen)
        overlap[kind] = sorted(set(ids)&seen)
    registry["public-pilots"] = extra
    ledger.exclusions(registry)
    return dict(sources=PILOTS,public_regression_only=overlap)


def _at_release(source):
    """Shift only Home dwell and re-certify the full G command timeline."""
    if "gen2_brake_sweep" in source:
        return source
    probe = source["gen2_probe"]
    q = np.asarray(probe["q"])
    full, timing = timed_path(q, source["n"], True)
    cfg = source["gen2_carry"]
    cert = dict(cfg["certificate"],path_sha256=sha256(full.tobytes()).hexdigest())
    _require(timing["gen2_brake_sweep"]["source_sha256"] == cfg["certificate"]["path_sha256"],
             "different original four-axis clock")
    row = dict(source, **timing, gen2_carry=dict(cfg,certificate=cert))
    _require(np.array_equal(frozen.carry.commanded_path(row),full), "unapproved arm retiming")
    return dict(row,scene=train.physical_id(row))


def _restart(key, rng):
    stop = 2*rng.randint(78,100)
    choice = rng.choice((MATES[key[0]]+key[1], MATES[key[0]]+MATES[key[1]], key[0]+MATES[key[1]]))
    return dict(n=stop+220+rng.randint(169,217), gen2_restart="stand",
                switch=[[stop,[0.,0.,0.]], [stop+220, velocity(choice).tolist()]])


def _abrupt(key, rng):
    tick = rng.randint(118,148)
    flip = MATES[key[0]]+key[1]
    swap = key[0]+MATES[key[1]]
    first, second = rng.sample((flip,swap), 2)
    other = rng.choice([k for k in KEYS if (key[0] in "AD") != (k[0] in "AD")])
    return dict(switch=[[tick,velocity(first).tolist()], [tick+28,velocity(second).tolist()],
                        [tick+rng.randint(140,168),velocity(other).tolist()]])


def _impact(source, prior, rng):
    key = source["key"]
    i = KEYS.index(key)
    if prior:
        old, = prior["gen2_impacts"]["events"]
        region = old["region"]
        phase = (3 if old["start"]+old["requested_ticks"] >= prior["n"] else
                 2 if old["start"] > prior["gen2_probe"]["half_ticks"] else
                 0 if key in ("WE","AQ") else 1)
    else:
        region = ("plate","housing","front_leg","rear_leg","arm","body","plate","arm")[i]
        phase = (2,3,0,2,1,0,3,1)[i]
    spec = _profile(source,region,phase,rng.getrandbits(128),upper=key==("SE" if prior else "WQ"))
    event, = spec["events"]
    if prior:
        # Avoid reducing the historical magnitude for the same body region.
        event["impulse_ns"] = max(old["impulse_ns"],event["impulse_ns"])
    elif key=="SQ":
        event["impulse_ns"] = .10
    if phase == 3:
        # A final-release pulse would cover the last tracking window. Use
        # the full intermediate stop, then require an actual restart.
        drive = _restart(key,rng)
        event["start"] = drive["switch"][0][0]+rng.randint(1,6)
    else:
        start = event["start"]
        if start <= 215:
            tick = start+event["requested_ticks"]+rng.randint(101,119)
        else:
            tick = start-rng.randint(65,93)
        target = rng.choice([k for k in KEYS if k != key])
        drive = dict(switch=[[tick,velocity(target).tolist()]])
    return dict(drive,gen2_impacts=spec), PHASES[phase]


def _terrain(key, prior, rng):
    # Honour the first compound command. Alternate yaw afterwards to traverse
    # the height field and reach the flat exit instead of closing a circle.
    axis = "W" if key in ("WQ","WE","AE","DQ") else "S"
    first, second = rng.randint(99,115),rng.randint(285,305)
    turn = MATES[key[1]]
    if prior:
        kind, strength = ("climb" if axis == "W" else "descent"), 2.
    else:
        kind, strength = "undulation", (10. if axis == "W" else 5.)
    t = profile(kind,axis,strength,start=.40,ease=.20,core=.65)
    return dict(gen2_terrain=t,switch=[[first,velocity(axis+turn).tolist()],
                                        [second,velocity(axis+key[1]).tolist()]])


def _floor(key, first, i, rng):
    normal, offset = _plane(key,first,rng)
    a,b = .65, .95
    if i % 2:
        a,b = b,a
    return dict(before=a,after=b,normal=normal,offset_m=offset)


def _case(source, kind, prior, blocked, *, version=VERSION):
    key = source["key"]
    side = "weak" if prior else "new"
    rng = Random(f"{version}/{kind}/{side}/{key}")
    donor = _at_release(source) if kind == "m2" and not prior else source
    meta = dict(group=kind, side=side, donor=digest(donor), original=digest(source),
                source={k:donor[k] for k in frozen.CHANGED if k in donor})
    if prior:
        meta.update(anchor=prior["scene"], mechanism=PUBLIC[kind][0])
    # Retry only for input collisions. No
    # observed outcome, score, trajectory or policy influences registration.
    for attempt in range(64):
        if kind == "m2":
            drive = _restart(key,rng) if prior else _abrupt(key,rng)
        elif kind == "impact":
            drive,meta["requested_phase"] = _impact(donor,prior,rng)
        else:
            drive = _terrain(key,prior,rng)
        first = drive["switch"][0][0]
        # Counterbalance entry material across yaw and carrier class. Mirrored
        # commands sharing a terrain type still need distinct floor families.
        order = (int(key[1]=="E") + int(key[0] in "AD") + int(prior is None)
                 + tuple(PUBLIC).index(kind) + attempt)
        mat = _floor(key,first,order,rng)
        row = dict(donor,**drive,gen2_surface=mat,split="screen",deadline_trial=meta,
                   name=f"{version}-{kind}-{side}-{key}")
        if train.family(row) in blocked:
            continue
        row["scene"] = ledger._identity(row)
        if row["scene"] in blocked:
            continue
        _require(frozen.original(row) == donor, "changed approved carrier")
        return row
    raise ValueError(f"no disjoint public challenge for {kind}/{side}/{key}")


def _course_check(row):
    """Check nominal command geometry only. Foot contact needs a physical receipt."""
    t = checked(row)
    cmd = commanded(row,row["n"])[:row["n"]]
    angle = (.01*np.cumsum(cmd[:,2])-.005*cmd[:,2])
    c,s = np.cos(angle),np.sin(angle)
    xy = .01*np.cumsum(np.column_stack((cmd[:,0]*c-cmd[:,1]*s,
                                        cmd[:,0]*s+cmd[:,1]*c)),axis=0)
    advance = xy[:,0]*(1 if t["axis"] == "W" else -1)
    lateral = float(np.max(abs(xy[:,1])))
    margin = float(advance[-1]-t["exit_m"])
    _require(lateral < 1.55 and advance.min() > -.25 and margin >= .60,
             "nominal path cannot clear the course")
    return dict(axis=t["axis"],kind=t["kind"],planned_exit_margin_m=margin,
                planned_lateral_m=lateral)


def _proof(row):
    meta = row["deadline_trial"]
    src = frozen.original(row)
    arm = frozen._targets(src)
    n = row["n"]
    _require(row["split"] == "screen" and row["tail"] == 300 and row["scene"]==ledger._identity(row)
             and not {"robust","train_block","ablate","boot"}.intersection(row), "invalid public row")
    exposure = row["gen2_carry"]["expected"]
    mode, kg = exposure["mode"], exposure["payload"]["mass_kg"]
    _require((mode,kg)==(("H",1.) if meta["side"]=="weak" else ("G",.5)),
             "outside demonstrated carrier")
    active = abs(np.diff(arm,axis=0)) > 1.e-10
    four = active.all(axis=1)
    speeds = (row["gen2_probe"]["speed_fraction"] if mode == "G"
              else [row["gen2_carry"]["certificate"]["rail"]["speed_fraction"]])
    _require(min(speeds) >= .20 and max(speeds) <= .65+1.e-12
             and sorted(surface(row)[2])==[.65,.95], "unverified rate or floor")
    proof = dict(scene=row["scene"],family=train.family(row),key=row["key"],
                 source=meta["original"],certified=meta["donor"],mode=mode,kg=kg,
                 side=meta["side"],group=meta["group"],
                 speed_fraction=speeds,requested_four_axis_ticks=int(four.sum()),
                 requested_braking_four_axis_ticks=int(four[n-1:].sum()),ticks=n+300)
    if meta["side"]=="weak":
        proof.update(anchor=meta["anchor"],mechanism=meta["mechanism"])
    if meta["group"]=="m2":
        if mode=="G":
            _require(four[n-1:].any() and np.diff(arm[:,0]).min()<0<np.diff(arm[:,0]).max(),
                     "no braking or rail reversal")
        else:
            _require("gen2_restart" in row, "unregistered restart")
    elif meta["group"]=="impact":
        events,plan = parse_plan(row["gen2_impacts"],n+300)
        event, = events
        (forces,end), = plan
        active = commanded(row,n+300)
        change = [0,*[x[0] for x in row["switch"]],n]
        windows = [(b-50,b) for a,b in zip(change,change[1:]) if active[a].any()]
        proof.update(region=event.region,requested_phase=meta["requested_phase"],
                     start=event.start,recovery_end=end,peak_n=float(np.linalg.norm(forces,axis=1).max()),
                     impulse_ns=event.impulse_ns,
                     windows=tracking_windows(windows,active,[(event.start,end)]))
    else:
        proof.update(_course_check(row))
    return proof


def _budget(panels, roles=1):
    boots = sum(ceil(len(rows)*roles/24) for rows in panels.values())
    count = roles*sum(map(len,panels.values()))
    ticks = roles*sum(c["n"]+300 for rows in panels.values() for c in rows)
    return dict(boots=boots,runs=count,ticks=ticks,budget_s=ceil(1.25*(190*boots+5*count+.022*ticks)))


def prepare(root):
    """Only public preparation data and signed arm donors are accessible."""
    root = Path(root)
    registry = ledger._json(root/"v2-physical997/splits.json",ledger.EXPOSED)
    ledger.exclusions(registry)
    pilots = _extend_public(root,registry)
    donors = ledger._donors(root/"v2-input975-split",ledger.DONORS)
    blocked = {x for item in registry.values() for ids in item.values() for x in ids}
    all_panels, stages = {}, {}
    for kind in PUBLIC:
        anchors = _anchors(root,kind)
        panels = defaultdict(list)
        proof = []
        for side,mode in (("weak","H"),("new","G")):
            for key in KEYS:
                prior = anchors[key] if side == "weak" else None
                row = _case(donors[226102,mode][key],kind,prior,blocked)
                info = _proof(row)
                proof.append(info)
                blocked.update((row["scene"],info["family"]))
                batch = kind+"-"+side
                if kind=="terrain":
                    batch += "-"+info["axis"]
                panels[batch].append(row)
        for rows in panels.values():
            frozen.carry.common_plant([frozen.original(r) for r in rows])
            _require(len({digest(r.get("gen2_terrain")) for r in rows})==1, "mixed height fields")
        if kind=="impact":
            _require({i["region"] for i in proof}==set(REGIONS)
                     and {i["requested_phase"] for i in proof}==set(PHASES)
                     and min(i["impulse_ns"] for i in proof)==.1
                     and max(i["impulse_ns"] for i in proof)==.9, "missing impact class")
        all_panels.update(panels)
        registry["qualification-"+kind] = {k:sorted(i[k] for i in proof) for k in ("scene","family")}
        stages[kind] = dict(panels=sorted(panels),proof=proof,budget_per_role=_budget(panels))
    counts = ledger.exclusions(registry)
    _require(all(counts["qualification-"+k]==dict(scene=16,family=16) for k in PUBLIC),
             "repeated qualification family")
    return all_panels, registry, dict(stages=stages,counts=counts,pilots=pilots,
                                      budget_per_role=_budget(all_panels))


def register(root, folder):
    panels, splits, summary = prepare(root)
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    pins = {name:train._save(folder/(name+".json"),batch) for name,batch in panels.items()}
    gaps = train._save(folder/"gaps.json",[
        dict(axis=axis,target=goal,registered=scope,validator=validator,reason=reason)
        for axis,goal,scope,validator,reason in GAPS])
    record = dict(summary,version=VERSION,preliminary=True,promote=False,executed=False,
                  public=True,panels=pins,blocked=ledger.EXPOSED,donors=ledger.DONORS,
                  inventory=train._save(folder/"splits.json",splits),gaps=gaps,
                  controls="Two seeds first, then matched correction off, previous and nominal separately",
                  incomplete="Reject irreversible policy losses immediately. Report unrun rows. "
                             "Hold missing evidence. Do not rescale the denominator or combine seeds.",
                  coverage="8 matched public challenge mechanisms and 8 new combinations per stage. "
                           "Exact older failures remain separate public regressions.",
                  per_seed_per_stage=dict(balance=16,stand=16,command_min=15,prior_losses=0,off_losses=0),
                  anchors=PUBLIC)
    return train._save(folder/"qualification.json",record)


def verify(root, folder, pin):
    """Regenerate public inputs and compare the complete registered batch byte for byte."""
    folder = Path(folder)
    report = ledger._json(folder/"qualification.json",pin)
    rows, splits, summary = prepare(root)
    _require(report["preliminary"] and not report["promote"] and not report["executed"]
             and set(report["panels"])==set(rows) and report["blocked"]==ledger.EXPOSED
             and report["donors"]==ledger.DONORS and report["gaps"] and report["public"]
             and ledger._json(folder/"splits.json",report["inventory"])==splits
             and all(digest(report[k])==digest(v) for k,v in summary.items()),"changed qualification scope")
    ledger._json(folder/"gaps.json",report["gaps"])
    for name,batch in rows.items():
        _require(ledger._json(folder/(name+".json"),report["panels"][name])==batch,
                 "changed signed panel")
    return summary["budget_per_role"]


def _exposure(kind, expected, row):
    if not row["observed"]:
        return False
    arm = row["arm"]
    _require(arm["mode"]==expected["mode"] and arm["payload_kg"]==expected["kg"],
             "different carrier readback")
    if kind=="m2" and expected["mode"]=="G":
        return arm["simultaneous_ticks"]>0 and arm["braking_four_axes_ticks"]>0
    if kind=="terrain":
        t = row["terrain"]
        _require(t["kind"]==expected["kind"] and t["axis"]==expected["axis"],
                 "different registered height field")
        return bool(t["complete"] and t["exposed"] and t["flat_after_release"])
    if kind=="impact":
        return bool(len(row["impact"])==1 and row["impact"][0]["passed"]
                    and row["impact"][0]["complete_impulse"] and row["impact"][0]["observed_recovery"]
                    and row["impact"][0]["start"]==expected["start"]
                    and row["impact"][0]["recovery_end"]==expected["recovery_end"])
    return True


def verdict(kind, seed, proof, scores):
    """A partial, single-seed screen from caller-authenticated row scores only.

    The caller verifies actor and plan identities before scoring each record
    with go2_gen2_deadline_bare.score. No promotion or holdout access follows.
    """
    _require(kind in PUBLIC and seed in train.SEEDS and set(scores)<={"candidate","previous","off","nom"}
             and len(proof)==16 and all(i["group"]==kind for i in proof)
             and {(r["key"],r["side"]) for r in proof}=={(k,v) for k in KEYS for v in ("weak","new")},
             "unregistered stage, roles or seed")
    expected = {item["scene"]:item for item in proof}
    _require(len(expected)==16, "duplicate public case")
    measures = {}
    for role in ("candidate","previous","off","nom"):
        rows = scores.get(role,{})
        _require(rows.keys()<=expected.keys(), "different screen")
        missing = []
        for scene,row in rows.items():
            _require(row["scene"]==scene and row["key"]==expected[scene]["key"], "wrong paired direction")
            # A documented collapse before reaching the event remains a
            # policy failure. A missing sensor alone cannot establish a loss.
            if row["balance"] and not _exposure(kind,expected[scene],row):
                missing.append(scene)
        measures[role] = dict(measured=len(rows),unrun=sorted(expected.keys()-rows.keys()),
                              unverified=sorted(missing),**{k:sum(bool(x[k]) for x in rows.values())
                              for k in ("balance","stand","command","passed","precise_stand")})
    candidate = scores.get("candidate",{})
    counts = measures["candidate"]
    valid = candidate.keys()-set(counts["unverified"])
    lost = {}
    for role in ("off","previous"):
        old = scores.get(role,{})
        shared = valid & old.keys()-set(measures[role]["unverified"])
        lost[role] = sorted(s for s in shared if old[s]["passed"] and not candidate[s]["passed"])
    hard = (counts["balance"]<len(candidate) or any(not candidate[s]["stand"] for s in valid)
            or sum(not candidate[s]["command"] for s in valid)>1 or any(lost.values()))
    incomplete = any(measures[k]["unrun"] or measures[k]["unverified"]
                     for k in ("candidate","previous","off"))
    decision = ("reject" if hard else "hold" if incomplete else
                "preliminary_only" if counts["passed"]>=15 else "reject")
    return dict(stage=kind,seed=seed,denominator=16,roles=measures,lost=lost,
                decision=decision,promote=False,freeze=False)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--verify")
    args = cli.parse_args()
    value = args.verify or register(args.root,args.folder)
    print(json.dumps(dict(pin=value,budget=verify(args.root,args.folder,value))))
