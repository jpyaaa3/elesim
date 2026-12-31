"""Paired first block. Same commands, stop times, noise streams and parent."""
import json
import random
from pathlib import Path
from .go2_gen2_first import plan, COMMANDS, controller, velocity

SEEDS = (226101, 226102)


def make(seed, pool, randomized):
    rng = random.Random(seed)
    tag = ("dr" if randomized else "nom") + str(seed)
    result = []
    for block in range(3):
        # Twenty matched pairs, 12 new, 4 retention, 4 near the AQ hold loss.
        scenarios = []
        for i in range(6):
            key = COMMANDS[(block*6+i)%8]
            c = pool[block][key]
            if not randomized:
                c = dict(key=key, gen2_ideal=True)
            scenarios.append((c,420,"arm"))
        for i in range(6):
            key = COMMANDS[(block*6+i+3)%8]
            u = velocity(key).tolist()
            t = rng.randrange(145,225)
            if i%3 == 0:
                other = ("A" if key[0] in "WS" else "W")+key[1]
                change = dict(switch=[[t, velocity(other).tolist()]])
            elif i%3 == 1:
                change = dict(switch=[[t, [*u[:2],0.]]])
            else:
                change = dict(cmd=[*u[:2],0.],switch=[[t,u]])
            scenarios.append((dict(key=key,gen2_ideal=True,**change),420,"switch"))
        d = rng.randrange(11,53)
        for i,offset in enumerate((-d,d,0,0)):
            key = COMMANDS[(4*block+i)%8]
            c = dict(key=key,gen2_ideal=True)
            if i>=2:
                c["cmd"] = velocity(key[0]).tolist()
            scenarios.append((c,420+offset,"retain"))
        for dt in (0,-8,4,12):
            c = dict(key="AQ",gen2_ideal=True,switch=[[160+dt,[0.,.35,0.]],[230+dt,[0.,.35,.8]]])
            scenarios.append((c,420,"failure"))
        rng.shuffle(scenarios)
        for i,(c,n,kind) in enumerate(scenarios+scenarios[:2]):
            for sign in (1,-1):
                common = dict(c,name=f"{tag}-{block}-{i}-{sign}", n=n, tail=220,
                              gen2_first=True, arm_diagnostics=True, branch=tag,
                              train_block=block, train_budget=25600, split="train", stratum=kind,
                              robust=dict(mode="gen2",sigma=.12,noise=100*seed+30*block+i,sign=sign))
                result.append(controller(common,"D2"))
    return result


def main():
    root = Path("local/go2-gen2-1222g1")
    for seed in SEEDS:
        pool = [{c["key"]: c for c in plan(seed*10+j) if c.get("dynamic")} for j in range(3)]
        for randomized in (False,True):
            cases = make(seed,pool,randomized)
            dest = root/cases[0]["branch"]/"plans/d2.json"
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_text(json.dumps(cases, sort_keys=True,allow_nan=False))
            print(dest,flush=True)


if __name__ == "__main__":
    main()
