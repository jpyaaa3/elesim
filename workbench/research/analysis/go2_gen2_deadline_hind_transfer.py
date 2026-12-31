"""Receipt and physical-prefix audit for the public second hind lift diagnostic."""
from argparse import ArgumentParser
import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_action_range as audit
from .go2_gen2_deadline_transfer_pairs import require, contents

PINS = {1:"5402320c3d8c9fe5d6b29db6819d78f395305ac631df8f7a47ab4f18d0b8bc12",
        2:"2fdf49063b51e92ffbed8f504aa43b3872a36a1ef2cd7052bf6ffa668a479eaa"}
PROBE = "9caf84a465ce0ccf8158ebc14e39669a93bb9ee26b5ce6ff0937da5555c65c51"


def lift_summary(z):
    x, phases=z["rows"],z["robust_phase"]
    yaw=np.deg2rad(x[:,6])
    side=1000*(np.cos(yaw)*x[:,15]-np.sin(yaw)*x[:,14])
    bound=min(len(phases),400)
    moves=[k for k in range(180,bound) if phases[k].startswith("place_") and phases[k]!=phases[k-1]]
    result=dict(moves=[(k,str(phases[k])) for k in moves])
    if len(moves)<3:
        return result
    k=moves[2]
    if phases[k] not in ("place_RL","place_RR"):
        return result
    i=12 if phases[k]=="place_RR" else 13
    other=25-i
    end=next((j for j in range(k+1,bound) if phases[j]!=phases[k]),bound)
    settle=next((j for j in range(end,bound) if phases[j] in ("settle","hold")),None)
    span=x[k:end]
    result.update(k=k,other_hind_n=x[k-1:k+1,i],lift_n=x[k,other],
                  loss_ms=10*int(np.sum(span[:,i]<=5)),
                  both_ms=10*int(np.sum((span[:,12:14]<=5).all(axis=1))),
                  side_start=side[k],side_end=side[end],settle=settle,
                  side_peak=float(max(abs(side[k:settle+1]))) if settle is not None else None,
                  roll_peak=float(max(abs(x[k:settle+1,4]))) if settle is not None else None)
    return result


def amended_meta(root,base,sid,meta):
    path="common/workbench/research/experiments/go2_gen2_turn_support.py"
    text=contents(root/path,meta["files"][path]).decode()
    code=contents(base/"v2-hind1241/probe.py",PROBE)
    node,=[n for n in ast.parse(code).body if isinstance(n,ast.Assign) and n.targets[0].id=="PATCH"]
    header="    class SupportedTurn(parent):"
    updated=text.replace(header,header+ast.literal_eval(node.value))
    new=dict(meta,files={**meta["files"],path:sha256(updated.encode()).hexdigest()})
    require(audit.src.dispatch.layout(new,audit.PLAN)[1]==PINS[sid],"different support change")
    return new


def assess(base,sid):
    seed=226100+sid
    root=base/"v2-scholar1235"/f"dr{seed}"
    src=audit.src
    meta=src.dispatch.metadata(root,src.dispatch.spec(str(sid)+"h0"))
    amended=amended_meta(root,base,sid,meta)
    rows=src._read(root/audit.PLAN,meta["files"][audit.PLAN])
    names={row["name"]+".npz" for row in rows}
    require(len(names)==4,"wrong H panel")
    old="teacher12341d2h" if sid==1 else "teacher12352d2h"
    new=f"teacher1239{sid}d2h"
    out=[]
    for row in rows:
        name=row["name"]
        a,ra=src._capture(base/"v2-raw1234",meta,old,audit.PLAN,name,names)
        b,rb=src._capture(base/"v2-raw1241",amended,new,audit.PLAN,name,names)
        with np.load(BytesIO(a),allow_pickle=False) as x, np.load(BytesIO(b),allow_pickle=False) as y:
            audit.cross.paired(x,y)
            n=min(len(x["write"]),len(y["write"]))
            require(np.array_equal(x["arm_target"][:n],y["arm_target"][:n]),"changed arm")
            phase=np.flatnonzero(x["robust_phase"][:n]!=y["robust_phase"][:n])
            trigger=int(phase[0]) if phase.size else None
            if trigger is not None:
                require(x["robust_phase"][trigger] in ("place_RL","place_RR")
                        and y["robust_phase"][trigger]=="transfer","unexplained phase change")
            first=audit.first_output(x,y,trigger)
            pin=meta["files"][audit.PLAN]
            out.append(dict(seed=seed,name=name,first=first,receipts=[ra,rb],
                            original=dict(audit.scores(x,row,pin),lift=lift_summary(x)),
                            changed=dict(audit.scores(y,row,pin),lift=lift_summary(y))))
    for i in range(2):
        for key in ("original","changed"):
            require(out[i][key]["prefix"]==out[i+2][key]["prefix"],"restart affected first stop")
    return out


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("base",type=Path)
    cli.add_argument("sid",type=int,choices=(1,2))
    args=cli.parse_args()
    print(json.dumps(assess(args.base,args.sid),allow_nan=False,default=lambda v:v.tolist()))
