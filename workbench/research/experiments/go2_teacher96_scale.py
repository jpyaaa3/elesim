"""Post-hoc response of two public parents to one frozen local proposal.

No optimization or feedback from the scoring window. The five fractions
are diagnostics of action interpolation, not new teacher eligibility.
"""
from hashlib import sha256
import json

import numpy as np

from . import go2_teacher96_refine as refine
from .go2_teacher96_live import Controller, capture, match, require, setup

PROPOSAL = "216dd82e8f719fb31bd7fd4ff7673239dfc405332bb7f245f3b75064c93793bc"
PERCENT = (0,25,50,75,100)


def proposal(path):
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()==PROPOSAL,"different proposal receipt")
    return np.array(json.loads(raw)["refinement"]["knots"],dtype=float)


def onset(obs,phase):
    # Only the restart detected in the preceding 56 ticks and current contact
    # authorize this diagnostic. No upcoming command can enable it.
    k=refine.BEGIN
    cmd=np.array([-.8,0.,.8])
    require(len(obs)>k and not obs[k-57,:3].any() and (obs[k-56:k+1,:3]==cmd).all(),
            "different restart timing")
    state=refine.signature(obs[k],obs[k-1],phase[k])
    require(state[:5]==("walk",True,False,False,True),"different initial support")


def run(a,plan,row,ab):
    rank=int(row["rank"])
    require(rank in (24,36),"only paired public restart histories")
    knots=proposal(a.scale)
    case,=[c for c in plan if c["name"]==row["source"] and c["robust"]["sha256"]==row["actor_sha256"]]
    old=a.base/row["relative_to_bound320"]
    require(sha256(old.read_bytes()).hexdigest()==row["sha256"],"different public parent")
    bundle=setup(a,plan,ab)
    work=a.output/f"{rank:03d}"
    work.mkdir()
    p=work/"P.npz"
    capture(bundle,case,p)
    require(not match(old,p),"parent not reproduced")
    with np.load(p,allow_pickle=False) as data:
        onset(data["robust_feedback"],data["robust_phase"])
    stats={}
    for value in PERCENT:
        sampler=refine.Candidate(row,knots*(value/100.),True)
        path=work/f"pct-{value:03d}.npz"
        replay=work/f"pct-{value:03d}-replay.npz"
        capture(bundle,case,path,sampler)
        with np.load(path,allow_pickle=False) as data:
            action=data["teacher_action"]
            count=int(data["teacher_active"].sum())
            onset(data["robust_feedback"],data["robust_phase"])
        b=refine.BEGIN
        reader=Controller(dict(row,local_begin=b,local_end_exclusive=b+8),"replay",None,action)
        capture(bundle,case,replay,reader)
        require(not match(path,replay) and not match(p,path,b),"pair did not reproduce")
        if value==0:
            require(not match(p,path) and count==0,"zero proposal changed parent")
        stats[str(value)]=dict(applied=count,cancel=sampler.cancel)
        print("FRACTION",rank,value,stats[str(value)],flush=True)
    return dict(proposal=PROPOSAL,rank=rank,source=row["sha256"],fractions=stats)
