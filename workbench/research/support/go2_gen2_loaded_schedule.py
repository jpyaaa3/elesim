"""Pinned moving load updates, shared by the standalone runner and scorer."""
import json
from pathlib import Path
from .go2_gen2_screen import digest, resolve, verify


ORDER = ("tip","cylinder","switch","hold","retain","edge")


def allocation(key):
    if key not in ORDER:
        raise ValueError("unknown training group")
    return (24,15360) if key in ("retain","edge") else (16,11520)


def materialize(cases,seed,sources):
    mode = cases[0]["gen2_carry"]["expected"]["mode"] if "gen2_carry" in cases[0] else "switch"
    static = "gen2_carry" in cases[0] and not cases[0].get("dynamic")
    if len(cases)==12:
        mode = "edge" if "switch" in cases[0] else "retain"
    practice = mode in ("edge","retain")
    kind = mode if practice else ("load" if static else ("arm_switch" if mode=="switch" else "load_arm"))
    result = {}
    for tag,(source,initial) in sources.items():
        version = initial["updates"]
        rows = []
        for i,case in enumerate(cases+cases[:2]):
            c = dict(case)
            if tag.startswith("nom"):
                for k in ("gen2_carry","gen2_dynamic_support","gen2_probe","domain","dynamic",
                          "release_arm_servo","arm_certificate"):
                    c.pop(k,None)
                c.update(gen2_ideal=True,gen2_walk_support="gravity")
            for sign in (1,-1):
                noise = 1000*seed + 20*int(version) + (10 if mode=="H" else 0) + i
                row = dict(c,name=f"{tag}-v{version}-{mode}-{i}-{sign}",split="train",
                           branch=tag,train_block=0,train_budget=15360 if practice else 11520,train_parent=initial,
                           parent_source=source,stratum=kind,credit_version=2,
                           credit_mode="same_tick",robust=dict(mode="gen2",sigma=.12,noise=noise,sign=sign))
                rows.append(row)
        result[tag] = rows
    return result


def panel(root,key,seed):
    labels(seed)
    allocation(key)
    path=root/"v2-block34"/f"{seed}-{key}.json"
    from .go2_gen2_training_pins import PINS
    if digest(path)!=PINS[path.name]:
        raise ValueError("changed training environment")
    cases=json.loads(path.read_text())
    count,budget=allocation(key)
    if len(cases)*2!=count or 2*sum(x["n"]+x["tail"] for x in cases)!=budget:
        raise ValueError("unbalanced training duration")
    return cases


def labels(seed):
    if seed not in (226101,226102):
        raise ValueError("unregistered load seed")
    return ("nom"+str(seed),"dr"+str(seed))


def task(key,tag):
    return f"block34-{key}-{tag}"


def successor(root,key,tag,plan,parent):
    """Check a whole completed update, not just the existence of an NPZ."""
    name=task(key,tag)
    src=root/name/"plans/d2.json"
    job=root/("jobs-"+name)
    data=job/"optimized/work/trials"
    meta=verify(job/"optimized")
    result=data/"results"
    ledger=json.loads((result/(tag+".json")).read_text())
    if (not meta["accepted"] or not meta["complete"] or len(ledger)!=1
            or meta["executor"]["gpu_uuid"]!="GPU-bad354e5-f275-d990-caab-8aa0025827d1"
            or meta["inputs"]["cases"]["."]["sha256"]!=digest(src)
            or json.loads(src.read_text())!=plan
            or meta["inputs"]["parent"]["."]["sha256"]!=digest(parent)):
        raise ValueError("unverified preceding load update")
    row=ledger[0]
    version=plan[0]["train_parent"]["updates"]+1
    dest=result/f"{tag}-v{version}.npz"
    files=json.loads((data/"receipt.json").read_text())["files"]
    traj=row["trajectories"]
    count,budget=allocation(key)
    if (row["batch"]!=0 or row["from_sha256"]!=digest(parent)
            or row["steps"]!=budget or row["to_sha256"]!=digest(dest)
            or files[dest.name]!=digest(dest) or len(traj)!=count
            or any(t["name"]!=c["name"] or t["budget_cut"] or t["fault"] or t["steps"]!=c["n"]+c["tail"]
                   or t["sha256"]!=files[t["name"]+".npz"] for c,t in zip(plan[:count],traj,strict=True))):
        raise ValueError("incomplete paired load update")
    return dest


def schedule(root,key,seed):
    tags=labels(seed)
    first=Path(resolve(root/"arm16")[tags[1]])
    sources={tag:(tags[1],dict(branch=tag,sha256=digest(first),updates=3)) for tag in tags}
    plans=materialize(panel(root,"tip",seed),seed,sources)
    parents={tag:first for tag in tags}
    order=ORDER
    if key not in order:
        raise ValueError("unknown load group")
    for version,group in enumerate(order,3):
        if key==group:
            return parents,plans
        report=json.loads((root/f"block34-{group}-{seed}-paired.json").read_text())
        outputs={tag:successor(root,group,tag,plans[tag],parents[tag]) for tag in tags}
        if (report["seed"]!=seed or report["group"]!=group or report["paired_ticks"]!=allocation(group)[1]
                or report.get("training_only") is not True
                or report["inputs"]!={tag:digest(path) for tag,path in parents.items()}
                or report["outputs"]!={tag:digest(path) for tag,path in outputs.items()}):
            raise ValueError("missing paired transport replay")
        parents=outputs
        sources={tag:(tag,dict(branch=tag,sha256=digest(path),updates=version+1))
                 for tag,path in parents.items()}
        next_key=order[order.index(group)+1]
        plans=materialize(panel(root,next_key,seed),seed,sources)


def registered(work):
    prefix,key,tag=work.name.split("-")
    seed=int(tag[-6:])
    if work.name!=task(key,tag) or tag not in labels(seed):
        raise ValueError("unknown load training job")
    parents,plans=schedule(work.parent,key,seed)
    if json.loads((work/"plans/d2.json").read_text())!=plans[tag]:
        raise ValueError("changed load training rows")
    return parents[tag]
