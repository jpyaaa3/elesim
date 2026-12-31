"""Screen physical replay of a captured DDS trajectory. No live latency claims."""
import json
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from workbench.tools.bench.runner import verify
from workbench.tools.bench.evidence import digest, write_json
from .go2_gen2_pair import GPU, NATIVE, require

PLAN = "7522b761284470640b27e09367cc5b3296d8245b9996a6171d2f52e6dd466dbb"


def counts(column):
    return dict(Counter(column.tolist()))


def measure(z,case):
    stream=case["gen2_stream"]
    n=stream["steps"]
    r,h,m,arm=z["rows"],z["history"],z["output"],z["arm"]
    require(r.shape==(n,31) and h.shape==(n,10) and m.shape==(n,12)
            and arm.shape==(n,18) and np.array_equal(r[:,0],np.arange(n)), "bad physical trace")
    require(all(np.isfinite(a).all() for a in (r,m,arm)),"nonfinite motion")
    attitude=Rotation.from_quat(r[:,[5,6,7,4]])
    angles=attitude.as_euler("xyz",degrees=True)
    body=attitude.inv().apply(r[:,8:11])
    yaw=attitude.inv().apply(r[:,11:14])[:,2]
    command=r[:,18:21]
    moving=(abs(command)>1e-8).any(axis=1)
    active=(r[:,21]>0)
    require(active[0] and np.all(np.diff(r[:,21])>=0),"invalid motion sequence")
    entries=stream["events"]
    for i,e in enumerate(entries):
        k=e["tick"]
        require(r[k,21]==i+1 and np.array_equal(command[k],e["effective"][0])
                and h[k,0]==(e["effective"][1] or ""),"wrong replay")
    sections=[]
    starts=[e["tick"] for i,e in enumerate(entries) if not i or e["key"]!=entries[i-1]["key"]]
    expiry=entries[-1]["tick"]+50
    starts.extend([expiry,n])
    for start,end in zip(starts,starts[1:]):
        t=slice(start,end)
        sections.append(dict(start=start,end=end,request=h[start,0],cmd=command[start].tolist(),
            writers=counts(h[t,5]),phases=counts(h[t,2]),mode=counts(h[t,3]),
            mean_v=[float(body[t,0].mean()),float(body[t,1].mean()),float(yaw[t].mean())],
            tilt=np.max(abs(angles[t,:2]),axis=0).tolist()))
    faults=np.flatnonzero(r[:,23])
    bad=np.flatnonzero(r[:,22]!=1)
    changes=np.where(h[1:,5]!=h[:-1,5])[0]+1
    healthy=np.arange(n)<(faults[0] if faults.size else n)
    return dict(healthy_writers=counts(h[moving & healthy,5]),healthy_command_ticks=int((moving & healthy).sum()),
                final_stand_ticks=int(np.cumprod(z["stance"][::-1,0]).sum()) if "stance" in z else None,
                steps=n,command_ticks=int(moving.sum()),writers=counts(h[moving,5]),
                torch_calls=counts(h[:,7]),stages=counts(h[:,8]),solver=json.loads(str(z["solver"])),
                first_fault=int(faults[0]) if faults.size else None, fault_reasons=counts(h[:,9]),
                non_single_writes=bad.tolist(),peak_roll_pitch=np.max(abs(angles[:,:2]),axis=0).tolist(),
                recovery_ticks=(r[:,24:26]!=0).sum(axis=0).tolist(),arm_roll_span=float(np.ptp(arm[:,5])),
                last_stage=h[-1,8],last_speed=float(np.linalg.norm(body[-1])),
                last100_load_n=float(np.min(r[-100:,14:18])),unloaded_ticks=int((r[:,14:18].sum(1)<1.).sum()),
                cycle_ms=np.percentile(r[:,-1],[50,95,99,100]).tolist(),
                transitions=[dict(k=int(k),writer=h[k,5],ms=float(r[k,-1])) for k in changes],segments=sections)


def inspect(job,plan):
    metadata=verify(job)
    require(metadata['accepted'] and metadata['complete'] and metadata['executor']['gpu_uuid']==GPU
            and metadata['inputs']['cases']['.']['sha256']==digest(plan) in (PLAN,"dad538544b2a32a065860036e15d65c6b96c1fb2d690422c716024a65d4a9d9d","1949215b94263629580ab84ec757000c73f15caa0ee23c5aeac9e5b87e175f1a"),"wrong input")
    data=job/'work/trials'
    require(NATIVE in json.loads((data/'engine.json').read_text()).values(),"native input")
    cases=json.loads(plan.read_text())
    files=json.loads((data/'receipt.json').read_text())['files']
    require(len(files)==len(cases),"missing case")
    result={}
    for c in cases:
        p=data/'results'/(c["name"]+'.npz')
        require(digest(p)==files[p.name],"receipt")
        with np.load(p) as z:
            require(json.loads(str(z["case"]))==c,"input changed")
            result[c["name"]]=measure(z,c)
    return result


if __name__=="__main__":
    job=Path(sys.argv[1])
    result=inspect(job,Path(sys.argv[2]))
    write_json(job.parent/"physical-replay.json",result)
    for k,v in result.items():
        print(k,v["writers"],v["peak_roll_pitch"],v["first_fault"],v["last_stage"])
