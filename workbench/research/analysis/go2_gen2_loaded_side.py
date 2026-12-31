"""Audit exposed second-lift trial against the exact original prefixes."""
import json
from pathlib import Path
import sys
import numpy as np

from .go2_gen2_credit import compare
from .go2_gen2_lift import inspect
from .go2_gen2_public_record import frozen
from .go2_gen2_screen import GPU,NATIVE,STAND,STAND_FILE,digest,require,verify,replay
from .go2_gen2_terminal import replay_trace
from ..support.go2_gen2_loaded_side import registered,SOURCES


def prefix(old,new,ref):
    a,b=inspect(old,ref),inspect(new,ref)
    k=a["tick"]
    require(b["tick"]==k and a["proposed"]==b["leg"],"unexpected second choice")
    changed=a["leg"]!=b["leg"]
    np.testing.assert_array_equal(old["rows"][:k+1],new["rows"][:k+1])
    np.testing.assert_array_equal(old["write"][:k],new["write"][:k])
    diff=np.flatnonzero(np.any(old["write"]!=new["write"],axis=1))
    if changed:
        require(len(diff) and k<=diff[0]<=k+2,"missing response")
        np.testing.assert_array_equal(old["rows"][:diff[0]+1],new["rows"][:diff[0]+1])
    else:
        require(not len(diff),"unexpected change")
        np.testing.assert_array_equal(old["rows"],new["rows"])
    return dict(before=a,after=b,changed=changed,first_write=int(diff[0]) if len(diff) else None)


def audit(root):
    parents=registered(root/"side26")
    folder=root/"jobs-side26/optimized"
    meta=verify(folder)
    data=folder/"work/trials"
    pins={tag:digest(Path(p)) for tag,p in parents.items()}
    require(meta["accepted"] and meta["complete"] and meta["executor"]["gpu_uuid"]==GPU
            and NATIVE in json.loads((data/"engine.json").read_text()).values()
            and digest(STAND_FILE)==STAND and all(meta["inputs"][k]["."]["sha256"]==v
                for k,v in dict(pins,cases=digest(root/"side26/plans/d2.json")).items()),"worker")
    result=compare(root,"side26",pins)
    result.update(promote=False,exposed=True,choices={})
    with np.load(STAND_FILE) as z:
        ref=dict(z)
    for trial,(key,_) in SOURCES.items():
        before=root/("jobs-"+trial)/"optimized"
        prior=verify(before)
        require(prior["accepted"] and prior["complete"] and all(prior["inputs"][k]==v
                for k,v in meta["inputs"].items() if k not in ("research","cases")),"input mismatch")
        source=before/"work/trials"
        files=json.loads((source/"receipt.json").read_text())["files"]
        for tag in ("base","dr226101","dr226102","nom226101","nom226102","off226101","off226102"):
            name=tag+"-"+key+".npz"
            p=source/"results"/name
            require(digest(p)==files[name],"changed original")
            with np.load(p) as old,np.load(data/"results"/name) as new:
                require(dict(json.loads(str(old["case"])),gen2_loaded_side=True)==
                        json.loads(str(new["case"])),"different condition")
                replay_trace(new,ref)
                if tag!="base":
                    model="dr"+tag[3:] if tag.startswith("off") else tag
                    replay(new,Path(parents[model]),ref["feet"])
                result["choices"][name]=prefix(old,new,ref)
    frozen(folder.parent/"side.json",result)
    return result


if __name__=="__main__":
    print(audit(Path(sys.argv[1]))["summary"])
