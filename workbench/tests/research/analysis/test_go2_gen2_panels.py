from dataclasses import replace
from hashlib import sha256
import pytest
from workbench.research.analysis.go2_gen2_panels import (
    COMMANDS, STRATA, Measurement, Panel, motion, paired_motion,
)


def key(*args):
    return sha256(repr(args).encode()).hexdigest()


def make(seed=1,split="A"):
    return Panel(seed,split,key(seed),tuple(
        Measurement(key(split,i,d,s),d,s,key(seed,split,i,d,s),True,True,7.,0,0,
                    (False,)*120+(True,)*100,True,False)
        for s in STRATA[1] for d in COMMANDS for i in range(4)))


def test_stage_zero_requires_one_complete_public_panel_per_seed():
    panels=[]
    for seed in (1,2):
        p=make(seed,"public")
        panels.append(replace(p,scenes=tuple(replace(r,stratum="home") for r in p.scenes[:32])))
    assert paired_motion(0,panels,(1,2))=={(1,"public"):32,(2,"public"):32}
    a,b=panels
    for bad in (replace(a,split="A"),replace(a,scenes=a.scenes[:-1]),
                replace(a,scenes=(replace(a.scenes[0],success=False),*a.scenes[1:])),
                replace(a,scenes=(replace(a.scenes[0],scene=key("other")),*a.scenes[1:]))):
        with pytest.raises(ValueError):
            paired_motion(0,[bad,b],(1,2))
    with pytest.raises(ValueError):
        paired_motion(1,panels,(1,2))


def test_paired():
    panels=[make(i,s) for i in (1,2) for s in "AB"]
    assert set(paired_motion(1,panels,(1,2)).values())=={64}
    for bad in (replace(panels[0],split="B"),replace(panels[1],seed=2),
                replace(panels[1],bundle=key("changed"))):
        with pytest.raises(ValueError):
            paired_motion(1,[panels[0],bad,*panels[2:]],(1,2))
    with pytest.raises(ValueError):
        paired_motion(1,panels,(1,1))


@pytest.mark.parametrize("delta",[
    dict(direction="WE"),dict(peak_deg=float('nan')),dict(applied=False),
    dict(intervention_ticks=1),dict(unsafe_ticks=1),dict(completed=False),
    dict(stand=(True,False)+(True,)*218),dict(stand=(True,)*219),
    dict(success=False,previously_passed=True),dict(raw_sha256=""),dict(peak_deg=10.01),
])
def test_reject_unsafe_or_missing(delta):
    p=make()
    with pytest.raises(ValueError):
        motion(1,replace(p,scenes=(replace(p.scenes[0],**delta),*p.scenes[1:])))


def test_direction_threshold_and_duplicate():
    p=make()
    with pytest.raises(ValueError,match="direction"):
        motion(1,replace(p,scenes=tuple(replace(r,success=i not in (0,32)) for i,r in enumerate(p.scenes))))
    with pytest.raises(ValueError):
        motion(1,replace(p,scenes=(p.scenes[1],*p.scenes[1:])))
