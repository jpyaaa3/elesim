"""Expose downstream commands from the failed continuous run as separate diagnostics."""
import json
from copy import deepcopy
from pathlib import Path
import sys


def split(trials):
    for name,a,b,start,roll in [
        ("wasd",2024,2172,2024,False),("wasd-roll",2024,2172,2024,True),
        ("straight",299,391,299,False),("turn-change",598,866,598,False),
        ("pivot",1074,1193,1074,False),("shift",1400,1918,1400,False),
        ("expiry",254,289,254,False),("release",254,289,254,False),
    ]:
        c=deepcopy(trials[0] if name in ("expiry","release") else trials[2 if roll else 1])
        c["name"]=name
        c["start"]=0
        stream=c["gen2_stream"]
        stream["origin_ns"]=stream["events"][0]["t"]
        seq=[e for e in stream["events"] if a<=e["tick"]<=b]
        if not seq or seq[0]["tick"]!=start or seq[-1]["tick"]!=b:
            raise ValueError("wrong source segment")
        for j,e in enumerate(seq,1):
            e["tick"]-=start
            e["effective"][2]=j
        if name=="release":
            # Public counterfactual only. The real trace remains untouched.
            stamp=stream["origin_ns"]+(b+50)*10000000
            seq.append(dict(key="release",tick=b-start+50,t=stamp,synthetic=True,
                body=dict(command="target",source="go2_teleop",go2_vel=[0.,0.,0.]),
                effective=[[0.,0.,0.],"brake",len(seq)+1,"teleop-brake",None]))
        stream.update(events=seq,steps=b-start+300,scope="fresh Stand, independent suffix",
                      source_grid_start=start)
        yield c


if __name__=="__main__":
    print(json.dumps(list(split(json.loads(Path(sys.argv[1]).read_text()))),allow_nan=False))
