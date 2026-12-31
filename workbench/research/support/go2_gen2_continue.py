"""Deterministic paired v2 continuation from one verified v3 parent per seed."""
from collections import Counter
import json
from pathlib import Path
import sys

from .go2_gen2_screen import ALIGNED_BLOCKS, HISTORY, digest, resolve


def materialize(root, branch, parent):
    seed = int(branch[-6:])
    if branch not in ALIGNED_BLOCKS or parent.name != f"dr{seed}-v3.npz":
        raise ValueError("unknown v3 parent")
    original = root/"paired-aligned-v3"/branch/"plans/d2.json"
    history = root/"retention16/history16/plans/public.json"
    if digest(original)!=ALIGNED_BLOCKS[branch] or digest(history)!=HISTORY["history16"]:
        raise ValueError("changed exposed templates")
    # Only previous training and exposed histories. Never consume development A/B.
    previous = {c["name"]:c for c in json.loads(history.read_text())}
    near = ("retain-WE-175","joint-AQ-193","retain-AQ-164")
    template = dict(branch=branch, sha256=digest(parent), updates=3)
    rows = []
    seen = {}
    for src in json.loads(original.read_text()):
        block = src["train_block"]
        c = dict(src, credit_version=2, train_parent=template,
                 parent_source="dr"+str(seed), name="continue-"+src["name"],
                 robust=dict(src["robust"], noise=src["robust"]["noise"]+1000000))
        kind = c["stratum"]
        if kind=="arm":
            c["tail"]=300
        elif kind=="switch":
            # Six 80-tick shorter commands fund the six complete 300-tick tails.
            c["n"]=340
        elif kind=="failure":
            case = previous[near[block]]
            offset = seen.setdefault(block,{}).setdefault(c["robust"]["noise"],len(seen[block]))
            shift = (0,-7,5,11)[offset%4]
            c.update(key=case["key"], switch=[[t+shift,u] for t,u in case["switch"]])
        rows.append(c)
    # Use the same clock in both branches. The longest registered sweep
    # includes the release sample, so borrow ticks from shorter arm paths.
    dr = "dr"+str(seed)
    source = root/"paired-aligned-v3"/dr/"plans/d2.json"
    if digest(source)!=ALIGNED_BLOCKS[dr]:
        raise ValueError("changed reference arm clock")
    templates = json.loads(source.read_text())
    for block in range(3):
        indices = [i for i in range(44*block,44*block+40,2) if rows[i]["stratum"]=="arm"]
        lengths = {i:len(templates[i]["gen2_probe"]["q"]) for i in indices}
        for i in indices:
            while rows[i]["n"] < lengths[i]:
                donor = max(indices,key=lambda j:rows[j]["n"]-lengths[j])
                if rows[donor]["n"]-lengths[donor]<2:
                    raise ValueError("arm exposure exceeds block budget")
                for sign in (0,1):
                    rows[donor+sign]["n"]-=2
                    rows[i+sign]["n"]+=2
    validate(rows)
    return rows


def validate(rows):
    if len(rows)!=132 or len({c["name"] for c in rows})!=132:
        raise ValueError("missing continuation reserve")
    for j in range(3):
        cases=[c for c in rows if c["train_block"]==j]
        count=Counter()
        if len(cases)!=44:
            raise ValueError("incomplete update")
        for i in range(0,44,2):
            a,b=cases[i:i+2]
            if (a["robust"]["sign"]!=1 or b["robust"]["sign"]!=-1
                    or dict(a,name=b["name"],robust=dict(a["robust"],sign=-1))!=b):
                raise ValueError("exploration mismatch")
            if i>=40:
                continue
            if a["train_budget"]!=25600 or a["n"]-max((t for t,_ in a.get("switch",[])),default=0)<50:
                raise ValueError("invalid exposure")
            if a.get("dynamic") and len(a["gen2_probe"]["q"])>a["n"]:
                raise ValueError("incomplete sweep")
            count[a["stratum"]]+=2*(a["n"]+a["tail"])
        if count!={"arm":8640,"switch":6720,"failure":5120,"retain":5120}:
            raise ValueError("imbalanced physical budget")


def pair(root,seed):
    parent=Path(resolve(root/"arm16")["dr"+str(seed)])
    plans={k:materialize(root,k,parent) for k in ("nom"+str(seed),"dr"+str(seed))}
    for a,b in zip(*plans.values(),strict=True):
        for key in ("key","cmd","switch","n","tail","train_budget","train_block","stratum","robust"):
            if a.get(key)!=b.get(key):
                raise ValueError("unpaired "+key)
        if a.get("dynamic") or bool(b.get("dynamic"))!=(b["stratum"]=="arm"):
            raise ValueError("incorrect arm exposure")
    return parent,plans


def registered(work):
    prefix="continue21-"
    branch=work.name.removeprefix(prefix)
    if branch not in ALIGNED_BLOCKS or work.name!=prefix+branch:
        raise ValueError("unknown continuation")
    parent,plans=pair(work.parent,int(branch[-6:]))
    if json.loads((work/"plans/d2.json").read_text())!=plans[branch]:
        raise ValueError("changed continuation input")
    return parent


if __name__=="__main__":
    root,dest=map(Path,sys.argv[1:])
    for seed in (226101,226102):
        parent,plans=pair(root,seed)
        for tag,cases in plans.items():
            path=dest/tag/"plans/d2.json"
            path.parent.mkdir(parents=True,exist_ok=True)
            data=json.dumps(cases,sort_keys=True,allow_nan=False)
            if not path.exists():
                with path.open("x") as f:
                    f.write(data)
            if path.read_text()!=data:
                raise ValueError("refuse to overwrite another schedule")
            print(tag,digest(path),digest(parent))
