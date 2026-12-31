"""Paired Home/compound regressions. A common live start is an integration check only."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


MODES = dict(zip("W S A D WA WD SA SD Q E PW PS PA PD".split(),
                 ("forward", "backward", "left", "right", "forward_left", "forward_right",
                  "backward_left", "backward_right", "ccw", "cw", "shift_forward",
                  "shift_backward", "shift_left", "shift_right"), strict=True))
SHIFTS = {"PW": (.010, 0.), "PS": (-.025, 0.), "PA": (0., .025), "PD": (0., -.025)}
DIAGONAL = ("WA", "WD", "SA", "SD")
LEG = np.arange(12).reshape(3, 4).T.ravel()
JOINT = np.argsort(LEG)


def _case(key, path, split):
    if key not in MODES:
        raise ValueError(key)
    shift = key in SHIFTS
    cmd = [0., 0., 0.] if shift else [
        .8*(("W" in key)-("S" in key)), .35*(("A" in key)-("D" in key)),
        .8*(("Q" in key)-("E" in key))]
    n = 900 if shift else {"W": 1452, "S": 312, "A": 1440, "D": 1440}.get(key, 600)
    return dict(key=key, path=path, name=f"{split}-R-{path}-{key}", suite="R",
                r_mode=MODES[key], r_home=(path == "RHome" or shift), split=split,
                cmd=cmd, displacement=SHIFTS.get(key), n=n, tail=0 if shift else 220,
                settle=191 if split=="dev" else 180, film=False)


def regression_cases(path, split="dev", keys=None):
    """Generate on the host before staging. Do not double count overlapping walk/brake tests."""
    if split not in {"dev", "link", "full"}:
        raise ValueError(split)
    cases = [_case(key, path, split) for key in (keys if keys is not None else MODES)]
    if len({x["name"] for x in cases}) != len(cases):
        raise ValueError("repeated direction")
    if split != "full":
        return cases
    return [spec for case in cases for spec in _starts(case)]


def mirror(q):
    """Joint-major, like HomeGait.sample()."""
    x = np.asarray(q)
    return (x.reshape(-1, 3, 4)[:, :, [1, 0, 3, 2]] *
            np.array([-1., 1., 1.])[None, :, None]).reshape(x.shape)


def _array(x):
    return x.detach().cpu().numpy().copy()


class Regression:
    """Use the actual loaded Home policies. No teleop override or MPC handoff."""
    def __init__(self, case, gait):
        self.case, self.gait = case, gait
        self.robot, self.key = gait.robot, case["key"]
        self.home = case["r_home"]
        self.targets, self.knee, self.points, self.peak, self.owned = [], [], [], [], []
        self.sole = []
        self.table = np.empty((0,12))
        self.clearance = None
        self.start_heading = None
        self.warm_count = 0
        if self.key in ("W","S","A","D"):
            from go2_loop_gait_metrics import FloorClearance
            from go2_flat_ab import MODEL
            self.clearance = FloorClearance(MODEL / "robot.physics.urdf", [l.name for l in self.robot.links])
            self.indices = list(self.clearance.indices)

    def cache_start(self, resources):
        self.resources = resources
        self.initial = _array(self.robot.get_qpos())

    def warm(self, s):
        if self.home:
            self.gait.mode = self.case["r_mode"]
            self.gait.loads.append(s.loads.copy())
            if self.warm_count % 2 == 0:
                self.gait.warm_actor(s)
            self.warm_count += 1

    def prepare(self):
        if self.case["split"] == "full":
            _prepare(self)

    def measure(self, s):
        if self.start_heading is None:
            self.start_heading = float(s.rpy[0,2])
        if self.clearance is None:
            return
        pos = _array(self.robot.get_links_pos(links_idx_local=self.indices))
        quat = _array(self.robot.get_links_quat(links_idx_local=self.indices))
        _, _, sole, floor = self.clearance.measure(pos, quat, knee_metrics=True)
        self.knee.append(float(np.minimum(sole, floor).min()))
        self.sole.append(floor-sole)
        raw = self.robot.get_contacts(with_entity=self.gait.floor, is_padded=True)
        a, b, valid = [_array(raw[name]).ravel() for name in ("link_a", "link_b", "valid_mask")]
        first = self.robot.links[0].idx
        end = first + len(self.robot.links)
        link = np.where((a >= first) & (a < end), a, b)
        mask = valid.astype(bool) & (link >= first) & (link < end)
        for foot in self.gait.feet:
            mask &= link != foot.idx
        self.points.append(int(mask.sum()))
        force = abs(_array(raw["force_a"])[...,2]).ravel()
        self.peak.append(float(np.bincount(link[mask]-first, weights=force[mask], minlength=1).max()))

    def target(self, q):
        self.targets.append(np.asarray(q).reshape(12).copy())

    def step(self, k, s):
        gait = self.gait
        if k == 0:
            gait.mode = self.case["r_mode"]
            gait.entry_segment = None
            if not gait.loads:
                gait.loads.append(s.loads.copy())
            gait.begin(s)
            if self.key in ("W","S"):
                self.table = gait.policy.table[:,JOINT].copy()
            if self.key in ("W", "S") and self.case["split"] == "full":
                gait.heading[:] = self.start_heading
                gait.axis[:] = [np.cos(self.start_heading),np.sin(self.start_heading)]
                gait.side[:] = [-np.sin(self.start_heading),np.cos(self.start_heading)]
                gait.policy.h[:] = self.start_heading
        if k == self.case["n"]:
            gait.phase, gait.stop = "brake", k*.01
        if gait.tick != k:
            raise ValueError("inconsistent Home tick")
        if np.max(abs(s.rpy[0,:2])) > .22:
            raise ValueError("outside Home gait envelope")
        gait.airborne_ticks = gait.airborne_ticks+1 if np.max(s.loads)<1 else 0
        if gait.airborne_ticks >= 10:
            raise ValueError("Home lost support")
        self.owned.append(gait.loaded_stand_target is not None)
        gait.advance(s)
        if self.key in ("W","S"):
            self.target(gait.policy.goal)
        elif self.key in SHIFTS:
            self.target(gait.policy.target)
        elif self.key in DIAGONAL:
            self.target(gait.cts)

    def export(self):
        return dict(r_target=np.array(self.targets).reshape(-1,12), r_knee=self.knee, r_sole=self.sole,
                    r_base_table=self.table,
                    r_points=self.points, r_peak=self.peak, r_owned=self.owned,
                    r_heading=self.start_heading, **{"r_ref_"+k:self.gait.ref[k]
                    for k in ("body","rpy","joints","feet")})


def _rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _starts(case):
    """Read the actual original trial manifests, including offsets smaller than a CTS tick."""
    evidence = Path(__file__).resolve().parents[2] / "evidence"
    p, g = evidence/"curated/planning", evidence/"generated"
    key = case["key"]
    out = []

    def add(group, historical, **kwargs):
        out.append(dict({**case, **kwargs}, name=f"{case['name']}-{len(out):03d}",
                        r_group=group, historical=historical))

    if key == "W":
        walk = {(int(r["source"]),int(r["idle_tick"]),round(100*float(r["idle_offset_seconds"])))
                for r in _rows(g/"forward28-gpu2/net-mid/scores.csv")}
        for kind, count in (("forward",120), ("middle",20), ("unseen",20)):
            rows = _rows(g/f"stand-return/{kind}-gold-test/scores.csv")
            if len(rows)!=count:
                raise ValueError(kind)
            for r in rows:
                src, idle, phase = map(int, (r["source"],r["idle_tick"],r["phase"]))
                half = round(100*float(r.get("idle_offset_seconds",0)))
                add("brake20" if kind=="unseen" else "brake140", r["stand_and_brake_pass"]=="True",
                    source=src, heading=.06 if src==2 else -.06, wait=idle, half=half,
                    phase=phase, n=1440+phase*2, walk20=(src,idle,half) in walk)
        if sum(c["walk20"] for c in out)!=20:
            raise ValueError("missing net-mid walking starts")
    elif key == "S":
        for r in _rows(p/"go2_backward_28_forefoot_handoff.csv"):
            if r["controller"]=="after":
                src, idle, phase = map(int, (r["source"],r["idle_tick"],r["phase"]))
                add("back5", r["stand_and_brake_pass"]=="True", source=src,
                    heading=.06 if src==2 else -.06, wait=idle, half=0, phase=phase, n=288+phase*2)
    elif key in ("A","D"):
        for r in _rows(p/"go2_home_lateral_35_results.csv"):
            if r["direction"] == MODES[key]:
                add("lateral6", r["passed"]=="True",
                    heading=np.deg2rad(float(r["initial_heading_deg"])), wait=int(r["stand_ticks"]))
    elif key in ("Q","E"):
        for r in _rows(p/"go2_home_pivot_080_phase_landing_results.csv"):
            if r["direction"] == ("left" if key=="Q" else "right"):
                add("pivot48", r["drift_pass"]==r["stand_pass"]=="True", heading=0., wait=150,
                    phase_bin=int(r["phase_bin"]), n=round(100*float(r["stop_s"])))
    elif key in DIAGONAL:
        older = [_rows(g/f"{d}/braking.csv") for d in
                 ("diagonal-contact-arrest/final32", "diagonal-load-brake/after-film")]
        for r, a, b in zip(_rows(p/"go2_home_diagonal_brake_results.csv"), *older, strict=True):
            if [float(r["vx"]),float(r["vy"])] != case["cmd"][:2]:
                continue
            if any(r[k]!=a[k] or r[k]!=b[k] for k in ("vx","vy","wait","heading")):
                raise ValueError("diagonal distance references reordered")
            limits = [min(float(a[k]),float(b[k])) for k in ("final_distance_cm","peak_distance_cm")]
            add("diagonal32", r["all_pass"]=="1", heading=float(r["heading"]), wait=int(r["wait"]),
                reflected=False, limits_cm=limits, historical_precision=float(r["slip_mm"])<=10)
        root = g/"diagonal-rear-receive"
        # go2_diagonal_receive_ppo.validation: first two controllers per start
        # are the distance references. Key by the complete start, not nearest heading.
        references = {}
        for warm in ("original","reflected"):
            for r in _rows(root/f"paired-ppo/validation/{warm}/braking.csv"):
                ident = (warm,r["wait"],r["heading"],r["vx"],r["vy"])
                references.setdefault(ident,[]).append(
                    [float(r[k]) for k in ("final_distance_cm","peak_distance_cm")])
        for r in _rows(root/"unseen-left.csv"):
            if (r["experiment"]=="adaptive-holdout" and r["variant"]=="learned"
                    and [float(r["vx"]),float(r["vy"])] == case["cmd"][:2]):
                ok = (r["distance_pass"]==r["stand_ok"]=="1" and
                      float(r["slip_mm"])<=25 and float(r["max_cycle_net_deg"])<=.25)
                ident = tuple(r[k] for k in ("warmup","wait","heading","vx","vy"))
                limits = np.min(references[ident][:2],axis=0)
                values = [float(r[k]) for k in ("final_distance_cm","peak_distance_cm")]
                if np.all(values<=limits)!=(r["distance_pass"]=="1"):
                    raise ValueError("inconsistent extra distance references")
                add("diagonal_extra32", ok, heading=float(r["heading"]), wait=int(r["wait"]),
                    reflected=r["warmup"]=="reflected", limits_cm=limits.tolist())
    else:
        lateral = key in ("PA","PD")
        add("planted4", None, heading=0. if lateral else .05, wait=250 if lateral else 100)
    expected = dict(W=160,S=5,A=3,D=3,Q=24,E=24,WA=24,SA=24,WD=8,SD=8)
    if len(out)!=expected.get(key,1):
        raise ValueError(f"unexpected number of {key} starts")
    return out


def _prepare(reg):
    """Replay the archived start protocol in the single-environment comparison plant."""
    from elesim_sim.robot.go2.home_gait.diagonal import predict
    from elesim_sim.robot.go2.home_gait.straight import bounded_effort
    from elesim_sim.robot.go2.home_gait.equations import STAND_Q

    scene, robot, legs, names, arms, _, _ = reg.resources
    gait, case, key = reg.gait, reg.case, reg.key
    gait.clear()
    reg.warm_count = 0
    qpos = reg.initial.copy()
    quat = Rotation.from_quat(qpos[[4,5,6,3]])
    qpos[3:7] = (Rotation.from_euler("z",case["heading"])*quat).as_quat()[[3,0,1,2]]
    scene.reset()
    robot.set_qpos(qpos)
    robot.control_dofs_position(qpos[np.array(arms)+1],dofs_idx_local=arms)
    kp,kd = gait.ref["kp"], gait.ref["kd"]
    robot.set_dofs_kp(kp,dofs_idx_local=legs)
    robot.set_dofs_kv(kd,dofs_idx_local=legs)
    if key in ("PA","PD"):
        robot.set_dofs_kp(np.full(12,90.),dofs_idx_local=legs)
        robot.set_dofs_kv(np.full(12,6.),dofs_idx_local=legs)
        robot.control_dofs_position(STAND_Q,dofs_idx_local=legs)
        for _ in range(case["wait"]):
            scene.step()
        qpos = _array(robot.get_qpos())
        pitch = Rotation.from_quat(qpos[[4,5,6,3]]).as_euler("xyz")[1]
        qpos[3:7] = Rotation.from_euler("y",pitch).as_quat()[[3,0,1,2]]
        idx = np.array(legs)+1
        qpos[idx] = .5*(qpos[idx]+mirror(qpos[idx]))
        # Keep the final solved support loads, as in the regular 100 Hz loop.
        # Resetting qpos clears the Genesis contact cache. The first post-reset
        # solve is measured at k=1, never counted twice as an extra interval.
        gait.capture_loads()
        robot.set_qpos(qpos)
        robot.set_dofs_velocity(np.zeros_like(_array(robot.get_dofs_velocity())))
        return

    straight = key in ("W","S")
    static = key in ("Q","E","A","D")
    if straight:
        idle = Path(__file__).with_name("go2_home_backward_28_idle.npz")
        with np.load(idle) as bank:
            src = case["source"]-1
            actions = bank["actions"][:,src]
            w,x,y,z = bank["state"][0,src,3:7]
            reg.start_heading = float(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    ticks = case["wait"] if static else 2*case["wait"]+case.get("half",0)
    gait.solved_loads = np.zeros((1,4))
    for k in range(ticks):
        s = gait.sample()
        q, dq = s.q[0], s.dq[0]
        if static:
            if key in ("Q","E") and reg.home:
                gait.mode = case["r_mode"]
                if k >= ticks-25:
                    gait.loads.append(s.loads.copy())
                if not k%2:
                    gait.warm_actor(s)
            tau = bounded_effort(kp*(STAND_Q-q)-kd*dq, dq)
            robot.control_dofs_position(q+(tau+kd*dq)/kp,dofs_idx_local=legs)
        else:
            if straight:
                goal = STAND_Q+.25*actions[k//2,JOINT]
            else:
                if not k%2:
                    predict(gait,s,np.zeros((1,3)),case.get("reflected",False))
                goal = gait.cts[0]
            tau = bounded_effort(20*(goal-q)-.5*dq,dq)
            robot.control_dofs_force(tau,dofs_idx_local=legs)
        scene.step()
        gait.capture_loads()
        if key in ("A","D") and k>=ticks-25:
            reg.warm(gait.sample())
    if straight:
        # The original reset consumes the restored q/dq without an extra integration.
        q, dq = _array(robot.get_qpos()), _array(robot.get_dofs_velocity())
        scene.reset()
        robot.set_qpos(q)
        robot.set_dofs_velocity(dq)
        robot.control_dofs_position(qpos[np.array(arms)+1],dofs_idx_local=arms)


def _stand_start(rows, ref, earliest=0, owner=None, body_speed=False):
    """Original 100 Hz, 101-sample closed interval. No surrogate in_stand flags."""
    if len(rows)!=221:
        return None
    rot = Rotation.from_euler("xyz", rows[:,4:7], degrees=True).inv().as_matrix()
    local = np.einsum("tij,tfj->tfi", rot, rows[:,44:56].reshape(-1,4,3)-rows[:,None,1:4])
    speed = rows[:,14:17]
    if body_speed:
        speed = np.einsum("tij,tj->ti", rot, speed)
    good = (rows[:,10:14]>1).all(1) & (np.linalg.norm(speed[:,:2],axis=1)<=.03)
    good &= np.abs(rows[:,20:32]-ref["joints"]).max(1)<=np.deg2rad(3.)
    good &= np.linalg.norm(local[:,:,:2]-ref["feet"][:,:2],axis=2).max(1)<=.01
    good &= np.abs(rows[:,3]-ref["body"][2])<=.01
    good &= np.abs(rows[:,4:6]-np.rad2deg(ref["rpy"][:2])).max(1)<=1.
    if owner is not None:
        good &= owner
    return next((t for t in range(earliest,121) if good[t:t+101].all() and
                 np.linalg.norm(rows[t:t+101,1:3]-rows[t,1:3],axis=1).max()<=.01),None)


def _slip(rows):
    contact = rows[:,10:14]>1.
    feet = rows[:,44:56].reshape(-1,4,3)[:,:,:2]
    renew = np.ones_like(contact)
    renew[1:] = ~(contact[1:] & contact[:-1])
    anchors = np.maximum.accumulate(np.where(renew,np.arange(len(rows))[:,None],0),axis=0)
    d = feet-feet[anchors,np.arange(4)]
    return float(np.linalg.norm(d,axis=2).max())


def _turns(yaw, phase=0):
    start = 2*((-phase)%24)
    windows = np.lib.stride_tricks.sliding_window_view(yaw[start:],49)[::48]
    return float(abs(windows[:,48]-windows[:,0]).max()), float(abs(windows.mean(1)).max())


def _stand_owner(z, case):
    if case["r_home"]:
        owner = np.asarray(z["r_owned"],dtype=bool)
    else:
        owner = np.asarray(z["stages"][:-1])=="hold"
    return np.r_[owner,owner[-1]][case["n"]:]


def _straight(z, case, rows, result, xy, yaw, axis, slip, stand):
    n, key = case["n"], case["key"]
    sign = 1. if key=="W" else -1.
    phase = case.get("phase",n//2%24)
    stop = rows[n:]
    v0 = sign * (stop[0,14:16]@axis)
    target = .48*v0
    dist = sign*(xy[n:,0]-xy[n,0])
    path = float(abs(xy[n:,1]).max())
    net, mean = _turns(yaw[n:],phase)
    first = 2*((-phase)%24)
    first_means = [abs(yaw[n+t+2:n+t+49:2].mean()) for t in range(first,49,48)]
    h = 120 if stand is None else stand
    hold_yaw = abs(yaw[n+h:n+h+101]).max()
    knee = z["r_knee"]
    handoff = _stand_owner(z,case)
    distance = abs(dist[-1]-target)<=.05 and abs(dist[h]-target)<=.05
    result.update(speed_at_stop_m_s=v0, target_m=target, stop_distance_m=dist[-1], path_m=path,
                  stop_error_m=dist[-1]-target, distance_pass=distance, cycle_net_deg=net,
                  cycle_mean_deg=mean, hold_yaw_deg=hold_yaw,
                  brake_knee_m=min(knee[n:]), brake_nonfoot_points=max(z["r_points"][n:]),
                  front_unloaded_ms=int(10*np.sum((stop[:,10:12]<=1.).all(1))))
    brake = (stand is not None and distance and path<=.1 and slip<=.01 and net<=.25 and
             mean<=.5 and max(first_means)<=.5 and hold_yaw<=.5 and min(knee[n:])>=.15 and
             not z["r_points"][n:].any() and handoff[:121].any())
    cruise = sign*(xy[n,0]-xy[96,0])/((n-96)*.01)
    result.update(brake_pass=brake, cruise_m_s=cruise)
    if key=="S":
        result["pass"] = brake
        return
    centers = yaw[2:1441:2].reshape(30,24).mean(1)
    boundary = yaw[:1441:48]
    drift = abs(boundary-boundary[0]).max()
    step = abs(np.diff(boundary)).max()
    swing = None
    if "r_sole" in z:
        swing = (z["r_sole"][1:1441].reshape(30,48,2).max(1).min(1)>.01).mean()
    walk = (cruise>=.8 and abs(xy[:n+1,1]).max()<=.1 and step<=.25 and drift<=1. and
            abs(centers).max()<=.5 and min(knee[:1441])>=.15 and max(z["r_peak"][:1440])<=1.)
    result.update(walk_pass=None if swing is None else walk and swing>=.4,
                  walk_net_deg=step, walk_drift_deg=drift, walk_mean_deg=abs(centers).max(),
                  walk_knee_m=min(knee[:1441]), walk_path_m=abs(xy[:n+1,1]).max(), walk_swing=swing)
    result["pass"] = brake and result["walk_pass"] and result["mirror_max_rad"]==0.


def _lateral(z, case, rows, result, xy, yaw, axis, slip, stand):
    n = case["n"]
    sign = 1. if case["key"]=="A" else -1.
    speed = sign*(rows[96:n,14:16]@axis).mean()
    path = abs(xy[:,0]).max()
    boundaries = yaw[::48]
    means = yaw[1:1+(len(boundaries)-1)*48].reshape(-1,48).mean(1)
    net = abs(np.diff(boundaries)).max()
    knee = min(z["r_knee"])
    t = 120 if stand is None else stand
    hold_yaw = abs(yaw[n+t:n+t+101]).max()
    target = .48*(rows[n,14:16]@axis)
    errors = abs(xy[[n+t,-1],1]-xy[n,1]-target)
    air = rows[96:n,10:14]<1.
    flags = []
    for mask in ([True,False,False,True],[False,True,True,False]):
        flags.append((air==mask).all(1).reshape(-1,48).any(1))
    count = int((flags[0]&flags[1]).sum())
    result.update(cruise_m_s=sign*speed, path_m=path, cycle_net_deg=net,
                  cycle_mean_deg=abs(means).max(), boundary_deg=abs(boundaries).max(),
                  hold_yaw_deg=hold_yaw, knee_m=knee, diagonal_cycles=count,
                  stop_error_m=errors.max(), stop_distance_m=sign*(xy[-1,1]-xy[n,1]))
    result["pass"] = (stand is not None and abs(speed-.35)<=.01 and path<=.1 and net<=.25
                      and abs(means).max()<=.5 and abs(boundaries).max()<=1. and hold_yaw<=.5
                      and knee>=.15 and slip<=.01 and max(z["r_peak"])<=1. and errors.max()<=.05
                      and count==28 and rows[:,3].min()>.2)


def _score(z):
    case = json.loads(str(z["case"]))
    rows = z["rows"]
    key, n = case["key"], case["n"]
    complete = len(rows)==n+case["tail"]+1 and not str(z["fault"])
    result = dict(name=case["name"], key=key, path=case["path"], split=case["split"],
                  group=case.get("r_group","integration"), historical=case.get("historical"),
                  walk20=case.get("walk20",False), completed=complete, ticks=len(rows)-1,
                  fault=str(z["fault"]), shared_shift=key in SHIFTS, stand_s=None)
    result["pass"] = False
    if key in ("W","S"):
        q = z["r_target"][:n:2]
        begin = 48 if key=="W" else 12
        if len(q)>begin:
            delta = np.abs(q[begin:]-mirror(q[begin-12:-12]))
            result.update(mirror_checks=len(delta), mirror_exact=int((delta==0).all(1).sum()),
                          mirror_max_rad=float(delta.max()))
        if "r_base_table" in z and len(z["r_base_table"])==24:
            table = z["r_base_table"]
            result["table_mirror_rad"] = float(abs(table[12:]-mirror(table[:12])).max())
    if not complete or not np.isfinite(rows).all():
        return result
    if not np.array_equal(rows[:,0],np.arange(len(rows))):
        raise ValueError("R telemetry timeline mismatch")
    angle = float(z["r_heading"])
    axis = np.array([np.cos(angle),np.sin(angle)])
    side = np.array([-axis[1],axis[0]])
    xy = (rows[:,1:3]-rows[0,1:3])@np.column_stack([axis,side])
    yaw = np.rad2deg(np.unwrap(np.deg2rad(rows[:,6]))-angle)
    yaw -= 360*np.round(yaw[0]/360)
    if key in SHIFTS:
        goal = np.array(SHIFTS[key])
        feet = rows[:,44:56].reshape(-1,4,3)
        lost = int((rows[1:,10:14]<=1).any(1).sum())
        max_foot = np.linalg.norm(feet[1:,:,:2]-feet[0,:,:2],axis=2).max()
        result.update(final_mm=1000*(xy[-1]@goal)/np.linalg.norm(goal),
                      endpoint_error_mm=1000*np.linalg.norm(xy[-1]-goal),
                      max_foot_mm=1000*max_foot, lost_ticks=lost,
                      support_ok=not lost and max_foot<=.01)
        # The handoff specifies no standalone per-direction endpoint tolerance.
        # Require the paired controller comparison for a non-regression decision.
        result["pass"] = None if result["support_ok"] else False
        return result
    stop = rows[n:]
    slip = _slip(stop)
    ref = {k:z["r_ref_"+k] for k in ("joints","rpy","body","feet")}
    pivot = key in ("Q","E")
    straight = key in ("W","S")
    owner = _stand_owner(z,case) if straight else None
    earliest = 103 if pivot else 104 if key in ("A","D") else 0
    stand = _stand_start(stop,ref,earliest,owner,body_speed=pivot or key in DIAGONAL)
    drift = 100*np.linalg.norm(stop[:,1:3]-stop[0,1:3],axis=1)
    result.update(stand_s=None if stand is None else stand*.01, slip_mm=1000*slip,
                  final_distance_cm=drift[-1], peak_distance_cm=drift.max(),
                  stand_ok=stand is not None, cruise_vx=(xy[n,0]-xy[96,0])/((n-96)*.01),
                  cruise_vy=(xy[n,1]-xy[96,1])/((n-96)*.01),
                  cruise_rad_s=np.deg2rad(yaw[n]-yaw[100])/((n-100)*.01))
    if pivot:
        result.update(brake_drift_cm=drift.max(), final_turn_rad=np.deg2rad(yaw[-1]))
        result["pass"] = stand is not None and drift.max()<=1.
    elif key in DIAGONAL:
        net = abs(np.diff(yaw[n::48])).max()
        distance = (bool(np.all(np.array([drift[-1],drift.max()])<=case["limits_cm"]))
                    if "limits_cm" in case else None)
        result.update(cycle_net_deg=net, distance_pass=distance, slip25=slip<=.025, slip10=slip<=.01)
        # Link runs do not share the archived release state and cannot claim its distance gate.
        result["pass"] = stand is not None and slip<=.025 and net<=.25 and distance
        result["precision_pass"] = stand is not None and slip<=.01 and net<=.25 and distance
    elif straight:
        _straight(z, case, rows, result, xy, yaw, axis, slip, stand)
    else:
        _lateral(z, case, rows, result, xy, yaw, side, slip, stand)
    return result


def score_regression(file):
    """Report partial/integration results without upgrading them to original acceptance."""
    with np.load(file,allow_pickle=False) as z:
        score = _score(z)
    return {key:(value.item() if isinstance(value,np.generic) else value) for key,value in score.items()}


def compare_pair(home, candidate):
    """Require a physically identical entry snapshot for a paired result."""
    with np.load(home,allow_pickle=False) as a,np.load(candidate,allow_pickle=False) as b:
        left, right = (json.loads(str(z["case"])) for z in (a,b))
        for attr in ("split","key","n","tail","wait","half","heading","reflected","settle",
                     "phase","cmd","displacement","mu"):
            if left.get(attr)!=right.get(attr):
                raise ValueError(f"R pair mismatch: {attr}")
        if left["path"]!="RHome" or right["path"]=="RHome":
            raise ValueError("need original Home and one candidate")
        matches = np.array_equal(a["rows"][0,1:56],b["rows"][0,1:56])
        original, trial = score_regression(home),score_regression(candidate)
        if left["key"] in SHIFTS:
            same = matches and np.array_equal(a["write"],b["write"]) and np.array_equal(a["rows"],b["rows"])
            trial["shared_shift_match"] = same
            trial["pass"] = same and trial.get("support_ok",False)
        return dict(same_start=matches,home=original,candidate=trial)


def compare_planted_mirror(left, right):
    """Direct audit of 450 reflected actuator targets and their 900 physical intervals."""
    with np.load(left,allow_pickle=False) as a,np.load(right,allow_pickle=False) as b:
        l,r = [json.loads(str(z["case"])) for z in (a,b)]
        if ((l["key"],r["key"])!=("PA","PD") or l["path"]!=r["path"] or l["split"]!=r["split"]):
            raise ValueError("expected a matching left/right planted shift")
        same = np.array_equal(a["rows"][0,1:56],b["rows"][0,1:56])
        row = a["rows"][0]
        residual = np.r_[row[[4,6,14,15,16,17,18,19]],row[32:44],row[20:32]-mirror(row[20:32])]
        result = dict(same_start=same,symmetric=bool(abs(residual).max()<=1e-9),
                      mirror_max_rad=None,exact_ticks=0)
        if any(len(z["write"])!=900 or str(z["fault"]) for z in (a,b)):
            return result
        if any(not (z["write"][:,1]==1).all() for z in (a,b)):
            raise ValueError("planted lateral expected position servo")
        delta = abs(mirror(a["write"][:,7:][:,JOINT])-b["write"][:,7:][:,JOINT])
        result.update(mirror_max_rad=float(delta.max()),
                      exact_ticks=int((delta.reshape(450,2,12)==0.).all((1,2)).sum()),
                      path_mirror_mm=float(1000*abs((a["rows"][:,2]-a["rows"][0,2])
                                                  +(b["rows"][:,2]-b["rows"][0,2])).max()))
        return result
