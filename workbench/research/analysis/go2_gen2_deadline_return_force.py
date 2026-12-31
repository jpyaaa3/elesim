"""Paired 1241/1242 settling intervention. No inferred response beyond recorded motion."""
from argparse import ArgumentParser
import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_hind_transfer as prior
from .go2_gen2_deadline_reach_jump import STAND, STAND_FILE, rotation
from .go2_gen2_deadline_transfer_pairs import require, contents
from ..experiments.go2_repair_finish import _reaction_torque, LEG_ORDER

audit = prior.audit
PINS = {1:"dfc2865ef6f0ab539b1dceb777932cdd7b0544d5a5b6b73400717f61e9cf59b5",
        2:"cd6048228448e3d680e0e228fbcb85333686da518cefc6b288b0d1ea133824b0"}


def request(f, gain):
    axis=np.array([np.cos(f[5]),np.sin(f[5])])
    raw=105.*f[6:8]
    if min(f[12:16])>5.:
        raw=raw+(gain-1.)*min(0.,float(raw@axis))*axis
    return raw


def damper(f, gain, kp):
    raw=request(f,gain)
    available=np.maximum(0.,f[12:16]-5.)
    speed=np.linalg.norm(raw)
    magnitude=np.minimum(.25*available,speed*available/max(available.sum(),1.))
    force=np.zeros((4,3))
    force[:,:2]=magnitude[:,None]*raw/max(speed,1.e-8)
    q=f[16:28][LEG_ORDER].reshape(4,3)
    raw_q=_reaction_torque(q,force@rotation(f[3:6]))/kp
    return (raw_q*(.06/np.maximum(.06,abs(raw_q).max(axis=1,keepdims=True)))).ravel()


def detail(z):
    x=z["rows"]
    info=audit.transition(z)
    start,hold=info["settle"],info["hold"]
    require(start is not None and hold is not None and len(x)>400,"incomplete first stop")
    feet=x[:,44:56].reshape(-1,4,3).mean(axis=1)
    axis=np.array([np.cos(np.deg2rad(x[399,6])),np.sin(np.deg2rad(x[399,6]))])
    a=np.deg2rad(x[:,6])
    speed=1000*(np.cos(a)*x[:,14]+np.sin(a)*x[:,15])
    return dict(body_mm=1000*(x[start,1:3]-x[399,1:3])@axis,
                feet_mm=1000*(feet[start,:2]-feet[399,:2])@axis,
                slide_range_mm=1000*np.ptp(z["arm_measured"][start:399,0]),
                backward_peak_mm_s=-min(speed[start:400]), vx_hold=speed[hold],
                vx301=speed[301],speed301_mm_s=1000*np.linalg.norm(x[301,14:17]),
                to_hold=hold-start)


def modified(root,base,meta,sid):
    code=contents(base/"v2-return1242/probe.py","e4cfd5cf558b54cb406f25d131707b8127e050a02a99c64e91d192dd72d57c20")
    extra,=[ast.literal_eval(n.value) for n in ast.parse(code).body
            if isinstance(n,ast.Assign) and n.targets[0].id=="EXTRA"]
    path="common/workbench/research/experiments/go2_repair_finish.py"
    old=contents(root/path,meta["files"][path]).decode()
    line="        requested = 105.*s.world_velocity[0, :2]"
    new=old.replace(line,line+extra)
    result=dict(meta,files={**meta["files"],path:sha256(new.encode()).hexdigest()})
    require(audit.src.dispatch.layout(result,audit.PLAN)[1]==PINS[sid],"wrong intervention")
    return result


def assess(base,sid):
    seed=226100+sid
    root=base/"v2-scholar1235"/f"dr{seed}"
    src=audit.src
    baseline=src.dispatch.metadata(root,src.dispatch.spec(str(sid)+"h0"))
    meta=prior.amended_meta(root,base,sid,baseline)
    trial=modified(root,base,meta,sid)
    pin=meta["files"][audit.PLAN]
    rows=src._read(root/audit.PLAN,pin)
    names={r["name"]+".npz" for r in rows}
    with np.load(BytesIO(contents(STAND_FILE,STAND)),allow_pickle=False) as ref:
        kp=ref["kp"][LEG_ORDER].reshape(4,3)
    result=[]
    for row in rows:
        name=row["name"]
        left,ra=src._capture(base/"v2-raw1241",meta,f"teacher1239{sid}d2h",audit.PLAN,name,names)
        right,rb=src._capture(base/"v2-raw1242",trial,f"teacher1242{sid}d2h",audit.PLAN,name,names)
        with np.load(BytesIO(left),allow_pickle=False) as x, np.load(BytesIO(right),allow_pickle=False) as y:
            audit.cross.paired(x,y)
            n=min(len(x["write"]),len(y["write"]))
            require(np.array_equal(x["arm_target"][:n],y["arm_target"][:n]),"changed arm")
            first=audit.first_output(x,y,180)
            k=first["first"]
            if k is not None:
                require(first["phase"]=="settle" and first["mode"]=="position_rad","unexpected motor change")
                f=x["robust_feedback"][k]
                require(np.array_equal(f,y["robust_feedback"][k]) and min(f[12:16])>5.,
                        "invalid support before initial change")
                delta=damper(f,.5,kp)-damper(f,1.,kp)
                actual=y["write"][k,-12:]-x["write"][k,-12:]
                np.testing.assert_allclose(actual,delta,rtol=1.e-5,atol=2.e-7)
                first["max_error_rad"]=abs(actual-delta).max()
            result.append(dict(seed=seed,name=name,first=first,receipts=[ra,rb],
                               original=dict(audit.scores(x,row,pin),detail=detail(x)),
                               changed=dict(audit.scores(y,row,pin),detail=detail(y))))
    for i in range(2):
        for key in ("original","changed"):
            require(result[i][key]["prefix"]==result[i+2][key]["prefix"],"different early history")
    return result


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("base",type=Path)
    parser.add_argument("sid",type=int,choices=(1,2))
    args=parser.parse_args()
    print(json.dumps(assess(args.base,args.sid),allow_nan=False,default=lambda x:x.tolist()))
