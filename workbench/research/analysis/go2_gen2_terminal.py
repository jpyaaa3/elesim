"""Replay the measured actuator change and verify its onset against the unmodified run."""
import json
import numpy as np
from .go2_gen2_pair import require
from .go2_gen2_last_contact import sample
from ..experiments.go2_gen2_terminal import Terminal, LEG_ORDER


def response(a,b,start,n):
    """Compare the same physical interval, including a delayed first Stand."""
    def features(rows):
        mask=rows[n+1:,9].astype(bool)
        hits=np.flatnonzero(mask)
        lost=np.flatnonzero(np.maximum.accumulate(mask)&~mask)
        return dict(first=int(hits[0])+1 if hits.size else None,
                    lost=int(lost[0])+1 if lost.size else None,
                    hold=int(np.cumprod(mask[::-1]).sum()),
                    angular_max=float(np.linalg.norm(rows[start:,17:20],axis=1).max()),
                    speed_max=float(np.linalg.norm(rows[start:,14:17],axis=1).max()),
                    min_load=float(rows[start:,10:14].min()))
    require(n<=start<min(len(a),len(b)),"premature or absent comparison")
    hits=np.flatnonzero((a[:min(len(a),len(b)),1:56]!=b[:min(len(a),len(b)),1:56]).any(axis=1))
    require(not hits.size or hits[0]>start,"response before motor write")
    return dict(before=features(b),after=features(a),first_response=int(hits[0]) if hits.size else None)


def replay_trace(z,ref):
    c=json.loads(str(z["case"]))
    model=Terminal(c.get("gen2_terminal"))
    kp=ref["kp"][LEG_ORDER].reshape(4,3)
    r=z["rows"]
    ph=z["stages"]
    pos=z["write"][:,1]==1
    trace=z["terminal_trace"]
    require(trace.shape==(pos.sum(),39) and np.isfinite(trace).all()
            and np.array_equal(trace[:,0],np.flatnonzero(pos)),"missing late writes")
    expected=z["robust_targets"][:,26:38] if "robust_targets" in z else z["write"][:,7:]
    periods=[(c["n"],len(pos))]
    if c.get("gen2_restart")=="stand":
        from ..experiments.go2_gen2_restart_clock import restart_clock, next_stop
        first,start,end=restart_clock(c)
        require(not pos[:first].any(),"premature first brake")
        admitted=np.flatnonzero(z["gen2_dispatch"][start:end,1]==-1)
        periods=[(first,len(pos))]
        if len(admitted):
            resumed=start+int(admitted[0])
            require(not pos[resumed:end].any(),"overlapping restart and brake")
            periods=[(first,resumed),(end,len(pos))]
    restarted=False
    for x in trace:
        k=int(x[0])
        if len(periods)==2 and not restarted and k>=periods[1][0]:
            model=next_stop(model,c["gen2_terminal"])
            restarted=True
        s=sample(r[k])
        target=model.apply(k,ph[k],s,kp,x[27:])
        np.testing.assert_allclose(target,expected[k],atol=1.e-10,rtol=0)
    np.testing.assert_allclose(model.export(),trace,atol=1.e-10,rtol=1.e-10)
    applied=trace[np.any(trace[:,15:27],axis=1)]
    end=int(applied[0,0]) if len(applied) else len(pos)
    for release,limit in periods:
        part=applied[(applied[:,0]>=release)&(applied[:,0]<limit)]
        if len(part):
            require(len(part)<=16 and part[-1,0]-part[0,0]<16
                    and np.max(abs(part[:,15:27]))<=.005000000001,"terminal budget exceeded")
    require(all(any(a<=x[0]<b for a,b in periods) and ph[int(x[0])] in ("settle","hold")
                for x in applied),"intervention outside four-support landing")
    return dict(ticks=len(applied),first=end if len(applied) else None,
                peak_rad=float(abs(trace[:,15:27]).max(initial=0.)))


def compare(z,base,ref):
    c=json.loads(str(z["case"]))
    c.pop("gen2_terminal")
    require(c==json.loads(str(base["case"])),"parent mismatch")
    result=replay_trace(z,ref)
    r=z["rows"]
    end=result["first"] if result["ticks"] else len(z["write"])
    require(np.array_equal(r[:end+1],base["rows"][:end+1])
            and np.array_equal(z["write"][:end],base["write"][:end]),"premature difference")
    if result["ticks"]:
        trace=z["terminal_trace"]
        applied=trace[np.any(trace[:,15:27],axis=1)]
        np.testing.assert_allclose(z["write"][end,7:]-base["write"][end,7:],applied[0,15:27],
                                   rtol=0,atol=1.e-10)
        result.update(response(r,base["rows"],end,c["n"]))
    elif len(r)!=len(base["rows"]):
        raise ValueError("unexplained difference")
    return result
