"""Replay quiet four-foot compensation from physical history and verify writes."""
import json
from ..experiments.go2_repair_finish import RepairFinish, _reaction_torque
from ..experiments.go2_compound_finish import LoadedFinish
from types import SimpleNamespace
import numpy as np
from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER
from scipy.spatial.transform import Rotation
from ..experiments.go2_gen2_stand_trim import StandTrim
from ..experiments.go2_gen2_loaded_gait import (
    Bound308Transfer, SettlingTrim, LastStep, prepare_forward_release, transfer_class,
)
from .go2_gen2_pair import require
from .go2_gen2_last_contact import sample


def restore(row):
    p,r,l,v,w,q,f=np.split(row,[3,6,10,13,16,28])
    return SimpleNamespace(pos=p[None],rpy=r[None],rot=Rotation.from_euler("xyz",r[None]).inv(),
        loads=l[None],world_velocity=v[None],omega=w[None],q=q[None],feet=f.reshape(1,4,3))


def brake(case, ref, stand, command):
    # Once position control starts, the initial CTS torque only affects
    # the first six ramp samples, never the phase clock or the hold target.
    vx,vy,w=command*np.asarray(case.get("scales",[1.,1.,1.]))
    law=case["event_stop"]
    tracked = case.get("gen2_stage_two") is True
    transfer = transfer_class(case)
    if vx<0 and case.get("reverse_stop") and (not w or case.get("reverse_turn")):
        law=case["reverse_stop"]
    elif vx==0 and vy and case.get("lateral_stop") and abs(vy)<case.get("lateral_limit",1.):
        law=case["lateral_stop"]
    elif vx<=0:
        cls = LastStep if tracked else LoadedFinish
        side_floor = vx == 0 and vy != 0 and case.get("gen2_side_floor") is True
        if side_floor and case.get("gen2_side_damping") is True:
            from ..experiments.go2_gen2_side_damping import damp_side
            cls = damp_side(cls)
        controller = cls(ref, stand)
        if side_floor:
            from ..experiments.go2_floor_return import FloorReturn
            controller.floor_return = FloorReturn()
        return controller
    if vx > 0 and case.get("gen2_turn_taper") is True:
        from ..experiments.go2_gen2_stance_taper import turn_transfer
        transfer = turn_transfer(transfer)
        if case.get("gen2_turn_support") is True:
            from ..experiments.go2_gen2_turn_support import supported_turn
            transfer = supported_turn(transfer)
    controller=transfer(ref, stand, law)
    controller.retry_front=controller.front_capture=True
    if vx>0 and w and "turn_swing_speed" in case:
        controller.swing_speed=case["turn_swing_speed"]
    return controller


def _bound_release(z, rows, finish, release, final):
    # The first position sample is downstream of braking. Recover the outgoing
    # diagonal from the first neutral tick and replay all delivered CTS inputs.
    requests = z["trace"][:, :3]
    require(0 < release < len(requests) == len(z["write"]), "missing bound308 release sample")
    prepare_forward_release(finish, sample(rows[release]), release)
    last = requests[release-1]
    expected = []
    for age in range(min(25, len(requests)-release)):
        if finish.departing is not None:
            finish.observe_release(age, sample(rows[release+age]))
        expected.append(last*finish.ramp_factor(age))
    np.testing.assert_allclose(requests[release:release+len(expected)], expected, rtol=0, atol=2.e-7)
    if final:
        require(z["release_offset"].item() == finish.release_offset, "wrong bound308 release offset")


class _SupportReplay:
    """Reconstruct gravity preload from measured support, independently of the worker."""

    def __init__(self):
        self.filtered = None
        self.force = 0.
        self.gravity_peak = self.total_peak = 0.
        self.active = 0

    def _gravity(self, s, kp):
        load = np.asarray(s.loads[0], dtype=float)
        speed = np.linalg.norm(s.world_velocity[0])
        rate = np.linalg.norm(s.omega[0])
        require(np.isfinite(np.r_[load, speed, rate, s.q[0]]).all(), "invalid stance support")
        lightest = load.min()
        if lightest <= 5. or speed >= .10 or rate >= .30:
            self.filtered = None
            self.force = 0.
            return np.zeros(12)

        target = 0.
        if lightest > 15. and speed < .035 and rate < .15:
            imbalance = load[:2].sum()-load[2:].sum()
            if self.filtered is None:
                self.filtered = imbalance
            else:
                self.filtered = (7*self.filtered+imbalance)/8
                target = max(0., (self.filtered-60.)/4)
        else:
            self.filtered = None
        self.force = min(np.clip(target, self.force-.35, self.force+.35),
                         9., (lightest-5.)/2)
        if not self.force:
            return np.zeros(12)
        reactions = np.zeros((4, 3))
        reactions[:2, 2], reactions[2:, 2] = -self.force, self.force
        q = s.q[0, LEG_ORDER].reshape(4, 3)
        delta = (_reaction_torque(q, reactions)/kp).ravel()
        return delta/max(1., np.max(abs(delta))/.015)

    def apply(self, s, kp, pitch, observed):
        gravity = self._gravity(s, kp)
        # Removing the independently reconstructed term leaves the original
        # pitch-only budget. A small sum cannot disguise excessive feedback.
        require(max(abs(pitch).max(), abs(observed-gravity).max()) <= .005000001,
                "excess hold trim")
        self.gravity_peak = max(self.gravity_peak, float(abs(gravity).max()))
        self.total_peak = max(self.total_peak, float(abs(observed).max()))
        self.active += int(gravity.any())
        require(self.gravity_peak <= .015000001 and self.total_peak <= .020000001,
                "excess stance compensation")
        return pitch+gravity


def check(z,ref, *, bound308=False):
    """Check recorded commands. Old bound308 jobs selected the brake by worker source."""
    warm=z["trim_warm"]
    stand=z["stand"].reshape(12)
    require(warm.shape==(120,52) and np.isfinite(warm).all(),"missing quiet-start feedback")
    case=json.loads(str(z["case"]))
    loaded = isinstance(z, dict) and z.get("_stance_load_profile") is True
    if loaded or "gen2_stance_load" in case:
        require(loaded and case.get("gen2_stance_load") is True and bound308 is True
                and case.get("gen2_brake_clock") == "cts", "unrequested stance load profile")
    side_floor = isinstance(z, dict) and z.get("_side_floor_profile") is True
    if side_floor or "gen2_side_floor" in case:
        require(side_floor and loaded and case.get("gen2_side_floor") is True
                and case.get("gen2_turn_taper") is True, "unrequested side floor profile")
    side_damping = isinstance(z, dict) and z.get("_side_damping_profile") is True
    if side_damping or "gen2_side_damping" in case:
        require(side_damping and side_floor and case.get("gen2_side_damping") is True,
                "unrequested side damping profile")
    turn_support = isinstance(z, dict) and z.get("_turn_support_profile") is True
    if turn_support or "gen2_turn_support" in case:
        require(turn_support and side_damping and case.get("gen2_turn_support") is True
                and case.get("gen2_turn_taper") is True, "unrequested turn support profile")
    warm_support = _SupportReplay() if loaded else None
    hold_support = _SupportReplay() if loaded else None
    policy=StandTrim(ref)
    initial = 0.
    for row in warm:
        sensed = restore(row[:40])
        delta=policy.apply(sensed)
        if loaded:
            initial = max(initial, float(abs(delta).max()))
            delta = warm_support.apply(sensed, policy.kp, delta, row[40:]-stand)
        np.testing.assert_allclose(row[40:],stand+delta,rtol=0,atol=2.e-8)
    require(type(bound308) is bool, "expected a boolean bound308 replay selection")
    if bound308:
        require(case.get("gen2_bound308", True) is True, "conflicting bound308 replay selection")
        case = dict(case, gen2_bound308=True)
    if "gen2_bound308" in case or "gen2_brake_clock" in case:
        transfer_class(case)
    clock_study = "gen2_brake_clock" in case
    tracked = case.get("gen2_stage_two") is True
    policy = (SettlingTrim if tracked else StandTrim)(ref)
    trace=z["terminal_trace"]
    # The fixed controller hands its position reference to the actor.
    # Its applied residual must remain visible in the final leg write.
    actor=z["robust_targets"] if "robust_targets" in z else None
    if actor is not None:
        require(actor.shape==(len(z["write"]),50), "missing learned command")
    restart=None
    if "gen2_dispatch" in z:
        age=z["gen2_dispatch"][:,1]
        resets=np.flatnonzero((age[:-1]>=0)&(age[1:]==-1))+1
        require(len(resets)<=1,"multiple restarts")
        if len(resets):
            restart=int(resets[0])
    hold=0
    peak=0.
    rows=z["rows"]
    phases=z["stages"]
    finish=None
    if clock_study:
        writes = z["write"]
        require(writes.shape == (len(rows)-1, 19) and z["trace"].shape == (len(writes), 39)
                and np.isfinite(z["trace"]).all() and np.isfinite(writes).all()
                and np.array_equal(rows[:, 0], np.arange(len(rows))),
                "invalid brake clock history")
        issued = np.flatnonzero(writes[:, 1] == 1)
        require(np.array_equal([row[0] for row in trace], issued),
                "missing position command in brake clock history")
    if case.get("gen2_bound308") and not len(trace) and "gen2_dispatch" not in z:
        # A failure before position control still has a verifiable ramp prefix.
        n = case["n"]
        if 0 < n < len(z["write"]) and rows[n-1,56] > 0:
            controller = brake(case, ref, stand, rows[n-1,56:59])
            _bound_release(z, rows, controller, n, True)
    for row in trace:
        k=int(row[0])
        if restart is not None and k>=restart:
            policy=StandTrim(ref)
            if loaded:
                hold_support.filtered = None
                hold_support.force = 0.
            restart=None
            finish=None
        if finish is None:
            last=np.flatnonzero(rows[:k,56:59].any(axis=1))
            require(len(last)>0,"missing last movement")
            finish=brake(case,ref,stand,rows[last[-1],56:59])
            if isinstance(finish, RepairFinish):
                finish.catch_ticks=finish.catch_limit
            if isinstance(finish, Bound308Transfer) and rows[last[-1],56] > 0:
                release = int(last[-1])+1
                require(release+24 <= k, "early bound308 position handoff")
                _bound_release(z, rows, finish, release, release == case["n"])
        sensed=sample(rows[k])
        # The first six position samples blend from the actual outgoing torque.
        # Older hold-only reports never needed that part of the trajectory.
        torque = z["trace"][k, 15:27] if clock_study else np.zeros(12)
        base=finish.command(sensed,torque)
        require(base is not None and finish.phase==phases[k],"unmatched placement phase "+str(k))
        trimmed = phases[k] == "hold" or (tracked and phases[k] == "settle")
        if not trimmed and not clock_study:
            continue
        pitch=policy.apply(sensed) if trimmed else np.zeros(12)
        delta = (hold_support.apply(sensed, policy.kp, pitch, row[27:]-base)
                 if loaded and trimmed else pitch)
        np.testing.assert_allclose(row[27:],base+delta,rtol=0,atol=2.e-8)
        expected=row[27:]+row[15:27]
        if actor is not None:
            require(actor[k,0]==k and actor[k,1]==1, "invalid hold command")
            np.testing.assert_allclose(actor[k,26:38],expected,rtol=0,atol=2.e-8)
            if clock_study:
                # Residuals use joint-major order, position writes use leg-major.
                expected = expected + actor[k,14:26][LEG_ORDER]
                np.testing.assert_allclose(actor[k,38:50],expected,rtol=0,atol=2.e-8)
            else:
                expected=actor[k,38:50]
        np.testing.assert_allclose(z["write"][k,7:],expected,rtol=0,atol=2.e-8)
        peak=max(peak,float(abs(pitch).max()))
        hold+=int(pitch.any())
    if not loaded:
        initial=float(abs(warm[:,40:]-stand).max())
    require(max(initial,peak)<=.005000001,"excess hold trim")
    result = dict(warm_peak=initial,hold_peak=peak,hold_active=hold)
    if loaded:
        for stage, support in (("warm", warm_support), ("hold", hold_support)):
            result[stage+"_gravity_peak"] = support.gravity_peak
            result[stage+"_gravity_active"] = support.active
            result[stage+"_total_peak"] = support.total_peak
    return result
