"""Development motion panel audit. Retention, learning credit and upper-bound
proof still need independent evidence. Never grants promotion by itself.
"""
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from ..support.go2_gen2_criteria import FLAT, RANDOM
import re
from workbench.research.experiments.go2_robust_factor_design import COMMANDS
from .go2_robust_acceptance_registry import require

STRATA = {
    0: ("home",),
    1: ("axis","switch"),
    2: ("load","load_arm","arm_switch"),
    3: ("friction","friction_load_arm","friction_reverse"),
    4: ("push","push_transfer","push_brake","push_arm"),
    5: ("slope","rough","friction_limit","push_limit","load_limit","arm_switch_fast"),
    6: tuple(format(i,"06b") for i in range(64)),
}
TOTAL_MIN = (32,62,93,93,124,186,380)
DIRECTION_MIN = (4,7,11,11,15,23,47)


@dataclass(frozen=True)
class Measurement:
    scene: str
    direction: str
    stratum: str
    raw_sha256: str
    completed: bool
    applied: bool
    peak_deg: float
    intervention_ticks: int
    unsafe_ticks: int
    stand: tuple[bool,...]
    success: bool
    previously_passed: bool
    profile: str = "legacy"

    def safe_motion(self):
        if self.profile == "legacy":
            return (0 <= self.peak_deg <= 10 and len(self.stand) == 220
                    and all(self.stand[-100:])
                    and not any(a and not b for a,b in zip(self.stand,self.stand[1:])))
        rules = {"flat": FLAT, "random": RANDOM}.get(self.profile)
        return rules is not None and rules.safe(self.stand, self.peak_deg)


@dataclass(frozen=True)
class Panel:
    seed: int
    split: str
    bundle: str
    scenes: tuple[Measurement,...]


def motion(stage,panel):
    require(type(stage) is int and stage in STRATA,"stage")
    require(type(panel.seed) is int and re.fullmatch("[a-f0-9]{64}",panel.bundle),"bundle")
    per=6 if stage==6 else 32
    size=per*len(STRATA[stage])
    rows=panel.scenes
    require(len(rows)==len(set(r.scene for r in rows))==len(set(r.raw_sha256 for r in rows))==size,"coverage or duplicate")
    require(Counter(r.direction for r in rows)==Counter({d:size//8 for d in COMMANDS}),"directions")
    require(Counter(r.stratum for r in rows)==Counter({s:per for s in STRATA[stage]}),"strata")
    if stage<6:
        require(all(v==4 for v in Counter((r.direction,r.stratum) for r in rows).values()),"direction per stratum")
    for r in rows:
        require(re.fullmatch("[0-9a-f]{64}",r.raw_sha256) and re.fullmatch("[0-9a-f]{64}",r.scene),"missing evidence")
        require(r.completed is True and r.applied is True,"incomplete or unverified dynamics")
        require(type(r.success) is bool and type(r.previously_passed) is bool,"missing paired result")
        require(type(r.peak_deg) in (float,int) and isfinite(r.peak_deg) and 0<=r.peak_deg,"tilt")
        require(all(type(v) is int and v==0 for v in (r.intervention_ticks,r.unsafe_ticks)),"unsafe")
        require(all(type(b) is bool for b in r.stand) and r.safe_motion(),
                "incomplete or revoked Stand")
        require(not r.previously_passed or r.success,"lost success")
    passed=[r for r in rows if r.success]
    require(len(passed)>=TOTAL_MIN[stage],"overall")
    for key in COMMANDS:
        require(sum(r.direction==key for r in passed)>=DIRECTION_MIN[stage],"direction "+key)
    for key in STRATA[stage]:
        required=per if stage==0 or key=="111111" else per-1
        require(sum(r.stratum==key for r in passed)>=required,"stratum "+key)
    return len(passed)


def paired_motion(stage,panels,seeds):
    require(type(stage) is int and stage in STRATA and len(seeds)==len(set(seeds))==2,"two independent seeds")
    splits=("public",) if stage==0 else ("A","B")
    index={(p.seed,p.split):p for p in panels}
    require(len(panels)==2*len(splits) and set(index)=={(seed,s) for seed in seeds for s in splits},"wrong seed/split")
    scores={k:motion(stage,p) for k,p in index.items()}
    if stage>0:
        for seed in seeds:
            a,b=(index[seed,s] for s in splits)
            require(a.bundle==b.bundle,"changed bundle")
            require({r.scene for r in a.scenes}.isdisjoint(r.scene for r in b.scenes),"exposed scene")
    for split in splits:
        a,b=(index[seed,split] for seed in seeds)
        require(a.bundle!=b.bundle,"reused trained model")
        require({(r.scene,r.direction,r.stratum) for r in a.scenes}==
                {(r.scene,r.direction,r.stratum) for r in b.scenes},"unpaired panels")
    require(len({r.raw_sha256 for p in panels for r in p.scenes})==sum(len(p.scenes) for p in panels),
            "reused rollout")
    return scores
