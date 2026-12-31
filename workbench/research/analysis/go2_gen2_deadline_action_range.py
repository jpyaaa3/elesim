"""First-release gain trials on the signed H panel. No promotion authority."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_brake_authority as brake
from . import go2_gen2_deadline_rail_crossover as cross
from . import go2_gen2_deadline_teacher_result as src
from .go2_gen2_deadline_motor_pair import first_output
from .go2_gen2_deadline_transfer_pairs import require, contents

PINS = {"teacher12371d2h": "33fa992891b165dd1e46cbd9e48adea11d1de50dc524c7841fb960fd1f36c9b1",
        "teacher12381d2h": "a10e2b45fc05206adc0145c9f99f00dfcb3bb7a487068e5bb543da1fecbc009d",
        "teacher12372d2h": "456a6419d534d09e631985ecb28d6fd916db16b7292c16fc232f0b7cb88ca985",
        "teacher12382d2h": "c5737e76ce6d471a52a0b7bed7026b183c21ade822c966f7e58a787bcb2cfdfe"}
PLAN = "plans/d2h.json"


def policy_trace(z, weights, gain):
    opts, ids, obs = z["rl_options"], z["rl_index"], z["robust_feedback"]
    require(len(z["write"]) >= 204 and (z["robust_phase"][180:204] == "decel").all()
            and not obs[180:204,:3].any(), "missing first deceleration")
    raw, goals, rows, writes = (z[k] for k in ("robust_policy_raw","robust_targets","rows","write"))
    require(np.isfinite(opts).all() and not writes[180:204,1].any(), "wrong mode")
    for item in opts:
        tick, ch, value, mean, sigma, logp = item[:6]
        require(sigma == logp == 0. and int(ch) == ch and 0 <= ch < len(weights)
                and abs(mean-weights[int(ch)]@item[7:])<1.e-12, "changed actor")
        altered = 180 <= tick < 204 and ch==brake.BRAKE and gain is not None
        require(abs(value-(np.arctanh(gain) if altered else mean))<1.e-12, "unexpected gain")
    prior = goals[179,14:26]
    active = []
    for k in range(180,204):
        if k%2==0:
            indices = ids[k//2]
            require((np.delete(indices,brake.BRAKE)==-1).all(), "mixed channels")
            j = int(indices[brake.BRAKE])
            basis = brake._basis(obs[k])
            if abs(basis).max() > 1.e-10:
                require(0<=j<len(opts) and opts[j,1]==brake.BRAKE and 180<=opts[j,0]<=k,
                        "unverified release option")
                wanted = np.tanh(opts[j,2])*basis
                active.append(k)
            else:
                require(j==-1, "ungated action")
                wanted = np.zeros(12)
            np.testing.assert_allclose(raw[k],wanted,rtol=2.e-6,atol=1.e-9)
            prior = brake.bounded(raw[k],prior)
        np.testing.assert_allclose(prior,goals[k,14:26],rtol=0.,atol=1.e-12)
        motor=brake._torque(goals[k,26:38]+prior,rows[k])
        np.testing.assert_allclose(motor,writes[k,-12:],rtol=1.e-7,atol=4.e-6)
    return active


def prefix(z):
    """Exclude the restart command at 400, include state from write 399."""
    if len(z["write"]) < 400:
        return None
    h=sha256()
    for a in (z["rows"][:400],z["rows"][400,:56],z["write"][:400],z["held_samples"][:581]):
        h.update(a.tobytes())
    return h.hexdigest()


def transition(z):
    phase = z["robust_phase"]
    history = z["rows"]
    opts = z["rl_options"]
    ids = z["rl_index"][:,brake.BRAKE]
    active = np.flatnonzero(ids >= 0)
    selected = opts[ids[active],0]
    reused = 2*active[(selected>=180)&(selected<204)]
    require(len(reused)>0 and np.all(phase[reused]=="decel") and reused[-1]<400,
            "leaked release choice")
    for k in reused[reused>=204]:
        basis = brake._basis(z["robust_feedback"][k])
        np.testing.assert_allclose(np.tanh(opts[ids[k//2],2])*basis,z["robust_policy_raw"][k],
                                   rtol=2.e-6,atol=1.e-9)
    def first(label):
        seen = np.flatnonzero(phase[180:400]==label)
        return 180+int(seen[0]) if seen.size else None
    end = next((i for i in range(int(reused[-1])+1, min(400,len(phase)))
                if phase[i]!="decel" or i%2==0),None)
    last = {}
    if len(history)>400:
        # Each dynamics condition depends on one measured frame.
        _, stats = src.judge.motion.stop_gate._dynamics(
            history[181:401][::-1],-1,src.judge.motion.RANDOM)
        last={key:400-v["first_tick"] for key,v in stats.items() if v["first_tick"] is not None}
    return dict(end=end,transfer=first("transfer"),settle=first("settle"),
                hold=first("hold"),last=last)


def scores(z, row, pin):
    m = cross.metrics(z,row,pin)
    first = m["stops"][0]
    pause = m["tracking"]["pauses"][0]
    info=transition(z)
    if first["terminal_hold"] is not None:
        require(first["terminal_hold"]==400-max(info["last"].values(),default=180),
                "different last hold")
    return dict(prefix=prefix(z),transition=info,passed=m["passed"],ticks=m["ticks"],fault=m["fault"],balance=m["balance"],
                command=m["command"],stand=m["functional"],precise=m["precise"],
                intermediate=pause["ok"],pause=pause,low_ms=m["rear_low_ms"],
                hold_ticks=first["terminal_hold"],excursion_mm=first["max_excursion_mm"],
                final=m["stops"][1],events=m["events"],before=first["velocity_before"])


def assess(base, job):
    require(job in PINS,"unknown panel")
    seed=226100+int(job[11])
    gain=-.95 if job.startswith("teacher1237") else .95
    root=base/"v2-scholar1235"/f"dr{seed}"
    meta=src.dispatch.metadata(root,src.dispatch.spec(job[11]+"h0"))
    rows=src._read(root/PLAN,meta["files"][PLAN])
    files={r["name"]+".npz" for r in rows}
    require(len(files)==4,"wrong cases")
    old_job="teacher12341d2h" if seed==226101 else "teacher12352d2h"
    checkpoint=base/f"jobs-brake780-dr{seed}/optimized/work/trials/results/dr{seed}-v10.npz"
    with np.load(BytesIO(contents(checkpoint,brake.V10[seed])),allow_pickle=False) as cp:
        weights=cp["actor"]
    specific="common/workbench/research/experiments/go2_gen2_deadline.py"
    actor=contents(root/specific,meta["files"][specific]).decode()
    code=contents(base/"v2-action1240/probe.py","fc4e4aeb55fc0e6bc1a178b2dce522d56642bbe3aae01b164449be4f5b5111ef").decode()
    patch=code.split('patch = f"""')[1].split('"""')[0].replace("{gain}",str(gain))
    line="    def choose(self, k, ch, f):"
    source=actor.replace(line,line+patch)
    amended=dict(meta,files={**meta["files"],specific:sha256(source.encode()).hexdigest()})
    require(src.dispatch.layout(amended,PLAN)[1]==PINS[job],"different intervention")
    out=[]
    for row in rows:
        name=row["name"]
        original, prior=src._capture(base/"v2-raw1234",meta,old_job,PLAN,name,files)
        trial, proof=src._capture(base/"v2-raw1240",amended,job,PLAN,name,files)
        with np.load(BytesIO(original),allow_pickle=False) as x, np.load(BytesIO(trial),allow_pickle=False) as y:
            cross.paired(x,y)
            n=min(len(x["write"]),len(y["write"]))
            require(np.array_equal(x["arm_target"][:n],y["arm_target"][:n]),"different arm input")
            first=first_output(x,y,180)
            require(first["first"] is not None and 180<=first["first"]<204,"no release change")
            for key in ("rl_sensors","robust_feedback","robust_targets","robust_phase"):
                require(np.array_equal(x[key][:180],y[key][:180]),"different approach "+key)
            policy_trace(x,weights,None)
            active=policy_trace(y,weights,gain)
            pin=meta["files"][PLAN]
            out.append(dict(seed=seed,gain=gain,job=job,name=name,first=first,active=active,
                            original=scores(x,row,pin),changed=scores(y,row,pin),receipts=[prior,proof]))
    for role in ("original","changed"):
        for first,second in ((0,2),(1,3)):
            a,b=out[first][role],out[second][role]
            if a["prefix"] is not None and b["prefix"] is not None:
                require(a["prefix"]==b["prefix"],"diverged before restart")
    return out


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("base",type=Path)
    cli.add_argument("job",choices=PINS)
    args=cli.parse_args()
    print(json.dumps(assess(args.base,args.job),allow_nan=False,default=lambda x:x.tolist()))
