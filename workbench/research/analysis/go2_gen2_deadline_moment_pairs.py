"""Verify support moment on the exposed 1233 panel against the 1206 control."""
from argparse import ArgumentParser
from collections import ChainMap
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_rehost_pairs as rehost
from .go2_gen2_deadline_clip_clock import LEG_ORDER, motor
from . import go2_gen2_deadline_pick_pairs as pick
from .go2_gen2_deadline_hind_height import feet
from .go2_gen2_deadline_fresh_report import provenance
from ..support import go2_gen2_deadline_migration as migration


pairs, swing = rehost.pairs, rehost.swing
require = pairs.require
SUFFIXES = rehost.SUFFIXES
STUDIES = ("moment-damp", "moment-reverse")


def frozen_jobs(base, pin):
    from ..support import go2_gen2_deadline_register_moment as registry
    data = pairs.read(base/"v2-frozen1233/inputs.json", pin)
    jobs = data["jobs"]
    parents, loader = rehost.frozen_jobs(base, registry.PARENT)
    require(data["public"] is data["input_only"] is True
            and data["sealed"] is data["promote"] is False
            and data["image"] == rehost.IMAGE and data["draw"] == rehost.DRAW
            and data["engine_loader"] == loader == migration.ENGINE_PIN
            and data["engine"] == migration.bench.ENGINE
            and set(jobs) == set(registry.ORDER) == {"1233"+s for s in SUFFIXES}
            and data["references"].keys() == jobs.keys(), "wrong support moment inventory")
    for number, job in jobs.items():
        suffix = number[4:]
        require(job["spec"] == migration.spec(number) and job["spec"]["study"] == STUDIES[int(suffix[1])-1]
                and job["reference"] == data["references"][number] == "v2-control1206"+suffix[0]+"0",
                "different seed, study or parent")
        registry.compare(job, parents["1206"+suffix])
    for i in ("1", "2"):
        plus, minus = (jobs["1233"+i+j] for j in ("1", "2"))
        require(plus["plans"] == minus["plans"] and plus["code"] != minus["code"]
                and plus["reference_scores"] == minus["reference_scores"], "unpaired signs")
    return jobs, parents, loader


def check_moment(z, study, active):
    """Check the un-clipped virtual work and reaction, using FK central differences."""
    ticks = active[active%2 == 0]
    if not ticks.size:
        return
    obs = z["robust_feedback"][ticks]
    moment = z["cts_swing_step"][ticks]
    ground = z["cts_moment_ground"][ticks]
    q = obs[:,16:28].reshape(-1,3,4).transpose(0,2,1)
    r,p = obs[:,3:5].T
    cr,sr,cp,sp = np.cos(r),np.sin(r),np.cos(p),np.sin(p)
    x = np.stack((cp,sp*sr,sp*cr),axis=1)
    y = np.stack((np.zeros_like(cr),cr,-sr),axis=1)
    world_up = np.cross(x,y)
    xy = feet(q) @ np.stack((x,y),axis=2)
    expected = np.einsum("ni,nij->nj",ground,xy)[:,::-1]*[-1.,1.]
    omega = np.einsum("nij,nj->ni",np.stack((x,y),axis=1),obs[:,9:12])
    error = omega + np.stack((sr,sp*cr),axis=1)/.08
    direction = 1 if study == "moment-damp" else -1
    require(abs(ground.sum(axis=1)).max() <= 1.e-10
            and np.allclose(moment,expected,rtol=0.,atol=1.e-10)
            and np.all(direction*(error*moment).sum(axis=1) <= 1.e-12),
            "unbalanced forces or wrong support moment")
    # Sine differences are exact for one revolute joint at a time.
    jac = np.stack([np.einsum("nij,nj->ni",feet(q+d)-feet(q-d),world_up)
                    for d in np.eye(3)*.001],axis=1)/(2.*np.sin(.001))
    offset = (jac*ground[:,None,:]).reshape(-1,12)/20.
    require(np.allclose(z["cts_swing_extra"][ticks],offset,rtol=0.,atol=1.e-12),
            "ground force does not explain joint command")


def audit_motor(z):
    """Isolate the effect of removing only the extra command at each visited state."""
    extra, base, step = (z["cts_swing_"+key] for key in ("extra", "base", "step"))
    ground = z["cts_moment_ground"]
    states, torque, _, issued, lower, upper = motor(z)
    y = z["robust_targets"]
    n = len(y)
    require(n > 0 and extra.shape == base.shape == (n,12) and step.shape == (n,2)
            and ground.shape == (n,4) and z["robust_feedback"].shape == (n,52)
            and z["robust_phase"].shape == (n,)
            and all(np.isfinite(x).all() for x in (extra,base,step,ground,z["robust_feedback"]))
            and np.array_equal(base+extra,y[:,26:38]), "wrong moment targets")
    total = y[:,14:26]+extra
    require(np.max(np.abs(extra)) <= .005000000001 and np.max(np.abs(total)) <= .040000000001
            and np.max(np.abs(np.diff(total,axis=0,prepend=np.zeros((1,12))))) <= .010000000001
            and all(np.array_equal(x[1::2], x[:-1:2]) for x in (total,extra,step,ground)),
            "broken residual budget, slew or 20 ms hold")
    active = extra.any(axis=1)
    require(not np.any(active & ~torque) and not np.any(ground[~active])
            and not np.any(step[~active]), "unexpected position or inactive effort")
    # Use the same physical state, native CTS and learned residual. An earlier stop
    # may have changed this entire history relative to the 1206 trajectory.
    native = 20.*(base+y[:,14:26]-states[:-1,20:32]) - .5*states[:-1,32:44]
    delta = (issued-np.clip(native,lower,upper))[:,LEG_ORDER]
    delta[~torque] = 0.
    require(not delta[~active].any(), "unexplained torque outside active ticks")
    return np.flatnonzero(active), delta


def prefix(a, b, case, writer, local, delta):
    """Only a changed final output can explain physical divergence, including after clipping."""
    k, j = writer["trigger"], writer["first"]
    require(j == (int(local[0]) if local.size else None), "first applied torque disagrees with replay")
    if k is None:
        pick.prefix(a,b,case,writer)
        return
    # Saturation can conceal a requested change for one or more writes. Each raw
    # demand was already replayed separately. Only issued torque must match there.
    def issued_only(z):
        return ChainMap({"trace": np.delete(z["trace"],np.s_[3:15],axis=1)},z)
    pick.prefix(issued_only(a),issued_only(b),case,writer)
    end = None if j is None else j+1
    for key in ("robust_phase", "robust_policy_raw", "gen2_dispatch"):
        if key in a or key in b:
            require(np.array_equal(a[key][:end],b[key][:end]), ("different native input",key))
    left, right = a["rl_options"], b["rl_options"]
    if j is not None:
        left,right = left[left[:,0]<=j],right[right[:,0]<=j]
    limit = None if j is None else j//2+1
    require(np.array_equal(left,right) and np.array_equal(a["rl_index"][:limit],b["rl_index"][:limit])
            and np.array_equal(a["trace"][:end,:3],b["trace"][:end,:3])
            and np.array_equal(a["robust_targets"][:end,:26],b["robust_targets"][:end,:26])
            and np.array_equal(a["robust_targets"][:end,26:38],b["cts_swing_base"][:end]),
            "different actor or CTS before first applied change")
    if j is not None:
        require(writer["mode"] == "torque_Nm"
                and np.array_equal(delta[j], b["write"][j,-12:]-a["write"][j,-12:]),
                "unexplained first motor change")


def traces(a, b, case, config, original, pulse):
    from ..support.go2_gen2_deadline_support_moment import verify
    require(config[0] in STUDIES and "cts_moment_ground" not in a
            and not any("cts_swing_"+k in a for k in ("base","extra","step")), "wrong moment pair")
    verify(case,b,config)
    motor(a)
    active, delta = audit_motor(b)
    check_moment(b,config[0],active)
    local = np.flatnonzero(delta.any(axis=1))
    writer = pairs.first_output(a,b,int(active[0]) if active.size else None)
    prefix(a,b,case,writer,local,delta)
    old, new = a["rows"], b["rows"]
    phase, feedback = b["robust_phase"], b["robust_feedback"]
    step, ground = b["cts_swing_step"], b["cts_moment_ground"]
    stops, covered = [], []
    for before, after in zip(swing.stop_plan(original),swing.stop_plan(pulse),strict=True):
        release, restart, _ = before
        require(before[:2] == after[:2] and release > 0
                and (restart is not None or release == case["n"]), "different stop schedule")
        end = release+24 if restart is None else min(restart,release+24)
        ticks = active[(active >= release) & (active < end)]
        changed = local[(local >= release) & (local < end)]
        first = int(changed[0]) if changed.size else None
        if ticks.size:
            vx,vy,wz = feedback[release-1,:3]
            require(wz != 0. and ((vx > 0. and vy == 0.) or (vx == 0. and vy != 0.))
                    and phase[release-1] == "walk" and not ticks[0]%2
                    and (phase[release:ticks[-1]+1] == "decel").all()
                    and not feedback[release:ticks[-1]+1,:3].any()
                    and np.all(ticks-ticks%2 <= release+21), "outside a registered turn stop")
            covered.extend(ticks.tolist())
        stops.append(dict(phase="pause" if restart is not None else "final",
                          release=release,restart=restart,trigger=int(ticks[0]) if ticks.size else None,
                          changed_ticks=ticks.tolist(),local_ticks=changed.tolist(),first_local=first,
                          torque_delta_nm=None if first is None else delta[first].tolist(),
                          step=None if first is None else step[first].tolist(),
                          ground_n=None if first is None else ground[first].tolist(),
                          original=pick.window(old,before,original),pulse=pick.window(new,after,pulse)))
    require(covered == active.tolist(), "intervention outside a stop")
    return dict(writer=writer,active_ticks=covered,torque_replayed_ticks=len(covered),stops=stops)


def compare(original_field, trial_field, original, pulse, seed, config):
    """Pass separate archive roots for locally recovered 1206 and 1233 files."""
    left, right = original["evidence"], pulse["evidence"]
    require(all(left[key] == right[key] for key in ("name", "engine"))
            and all(original[key] == pulse[key] for key in ("scene","key","role","checkpoint"))
            and original["role"] == f"dr{seed}-v10" and original["arm"]["mode"] == pulse["arm"]["mode"]
            and all(type(row[k]) is bool for row in (original,pulse) for k in pairs.FLAGS),
            "wrong public pair")
    with pairs.source(original_field, original) as a, pairs.source(trial_field, pulse) as b:
        case = swing.check_archive(a, original, "parent", seed)
        require(swing.check_archive(b, pulse, "parent", seed) == case, "changed public case")
        detail = traces(a, b, case, config, original, pulse)
    swing.compare_screen(original,pulse,detail["writer"])
    def outcome(row):
        return {key:row[key] for key in (*pairs.FIELDS, "ticks")}
    return dict(scene=original["scene"], arm=original["arm"]["mode"], key=original["key"],
                hashes=[left["hash"], right["hash"]], original=outcome(original),
                pulse=outcome(pulse), **detail)


def review(base, suffix, pin):
    require(suffix in SUFFIXES, "expected one signed 1233 suffix")
    base = Path(base).resolve()
    jobs, parents, loader = frozen_jobs(base, pin)
    number = "1233"+suffix
    name, job = "v2-control"+number, jobs[number]
    reference = migration.moment_reference(base, number)
    require(reference == job["reference"], "wrong verified parent")
    pairs.contents(base/reference/"scores.json", job["reference_scores"])
    seed, study = job["spec"]["seed"], job["spec"]["study"]
    prior, before = pairs.verified(base, reference, seed, swing.PUBLIC_REGRESSION)
    rehost.authority(base/reference, parents["1206"+suffix[0]+"0"], before, loader)
    rows, missing, _ = provenance(base, number, seed, job, study=study)
    require(not missing and len(rows)==16 and rows.keys() == before["parent"].keys(), "different 1233 scenes")
    rehost.authority(base/name, job, {"parent":rows}, loader)
    config = study, set(rows)
    field = base.parent/"go2-gen2-v2-field413"
    compared = [compare(field,field,original,rows[scene],seed,config)
                for scene,original in before["parent"].items()]
    result = pairs.read(base/"v2-deadline968"/name/"result.json")
    require(result["state"]=="verified" and result["code"]==0
            and sha256(pairs.contents(base/"v2-deadline968"/name/"job.json")).hexdigest()==result["request"],
            "unverified scheduler result")
    return dict(name=name, seed=seed, study=study, reference=reference, review=result["review"],
                reference_review=prior, public=True, promote=False, rows=compared)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("suffix", choices=SUFFIXES)
    cli.add_argument("--pin", required=True)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    base = Path.cwd().parent
    queue = base/"v2-deadline968"
    number = "1233"+args.suffix
    name = "v2-control"+number
    jobs, _, _ = frozen_jobs(base,args.pin)
    limit = datetime.now(swing.KST)+timedelta(seconds=len(jobs)*3960+120)
    require(swing.wait_for(queue,queue/name/"result.json",limit,[jobs[number]["reference"],name]),
            "incomplete support moment comparison")
    data = review(base,args.suffix,args.pin)
    raw = (json.dumps(data, sort_keys=True, allow_nan=False)+"\n").encode()
    with args.out.open("xb") as stream:
        stream.write(raw)
    print(name,sha256(raw).hexdigest(),sum(r["writer"]["first"] is not None for r in data["rows"]),
          flush=True)


if __name__ == "__main__":
    main()
