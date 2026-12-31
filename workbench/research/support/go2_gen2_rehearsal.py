"""Stage-two retention and transition practice. Never reuse evaluation rows."""
import json
from pathlib import Path
import sys

from ..experiments.go2_repair_evaluation import controller,velocity


def practice(group):
    def row(key,**extra):
        return controller(dict(key=key,n=420,tail=220,name=f"open-{group}-{key}",
                               gen2_ideal=True,gen2_first=True,gen2_walk_support="gravity",
                               gen2_terminal="angular135",arm_diagnostics=True,**extra),"D2")

    if group=="retain":
        return [row(k) for k in ("W","A","S","D","Q","E","WA","SD","WQ","SE","AQ","DE")]
    if group!="edge":
        raise ValueError("unknown practice")
    rows=[]
    # Keep the release at tick 420, distinct from the exposed stage-one panel.
    for key,other,tick in (("DE","SE",238),("AE","WE",238),("SQ","S",241)):
        for dt in (0,-12,6,17):
            c=row(key,switch=[[tick+dt,velocity(other).tolist()]])
            c["name"]+=f"-{tick+dt}"
            rows.append(c)
    return rows


if __name__=="__main__":
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    for group in ("retain","edge"):
        with (out/(group+".json")).open("x") as f:
            json.dump(practice(group),f,sort_keys=True,allow_nan=False)
