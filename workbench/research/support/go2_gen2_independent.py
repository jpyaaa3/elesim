"""Seed-specific training episodes with matched clocks within each pair."""
from pathlib import Path
import json
import sys

from .go2_gen2_strokes import strokes,common_plant
from .go2_gen2_carry_plan import rail_panels,light_hold
from .go2_gen2_switch_train import cases
from .go2_gen2_rehearsal import practice


def releases(seed,key):
    starts={"tip":1,"cylinder":5,"switch":9,"hold":13,"retain":17,"edge":23}
    first=starts[key]+(0 if seed==226101 else 28)
    count=6 if key in ("retain","edge") else 4
    # Put shorter strokes before later ones only where a longer rail motion
    # would otherwise still be active after release.
    return [420-d for d in range(first,first+count)]+[420+d for d in range(first,first+count)]


def generate(seed):
    index=seed-226100
    motions=list(strokes(2300+index))
    for key in ("tip","cylinder"):
        plan=[]
        for i,(span,half,g,h) in enumerate(sorted(motions,key=lambda v:v[1])):
            n=releases(seed,key)[i]
            c=dict(rail_panels(span,half,tip_kg=g/1000,cylinder_kg=h/1000,release=n))[key][i]
            plan.append(dict(c,name=f"open-{seed}-{c['name']}"))
        common_plant(plan)
        yield key,plan
    sweeps=sorted(cases(3000+index),key=lambda c:c["gen2_probe"]["half_ticks"])
    yield "switch",[dict(c,n=n) for c,n in zip(sweeps,releases(seed,"switch"),strict=True)]
    held=[light_hold(n,.05 if index==1 else .115)[i] for i,n in enumerate(releases(seed,"hold"))]
    common_plant(held)
    yield "hold",held
    for key in ("retain","edge"):
        yield key,[dict(c,n=n) for c,n in zip(practice(key),releases(seed,key),strict=True)]


if __name__=="__main__":
    root=Path(sys.argv[1])
    for seed in (226101,226102):
        for key,plan in generate(seed):
            path=root/f"{seed}-{key}.json"
            data=json.dumps(plan,sort_keys=True,allow_nan=False)
            if not path.exists():
                with path.open("x") as f:
                    f.write(data)
            if path.read_text()!=data:
                raise ValueError("changed training plan")
            print(path,flush=True)
