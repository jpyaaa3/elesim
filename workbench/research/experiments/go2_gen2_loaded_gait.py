"""Fixed part of the loaded D2 controller used in the two public studies.

The learned actor is downstream of this feedback. Keep these classes separate
from the historical brakes so older D2 trials retain their original behavior.
"""
from collections import deque
from functools import lru_cache

import numpy as np

if __package__:
    from .go2_compound_finish import LoadedFinish, _ease
    from .go2_repair_finish import RepairFinish, _reaction_torque
    from .go2_gen2_flight_launch import forefoot_ready, just_lifted
    from .go2_gen2_stand_trim import StandTrim, LEG_ORDER, wrench
else:
    from go2_compound_finish import LoadedFinish, _ease
    from go2_repair_finish import RepairFinish, _reaction_torque
    from go2_gen2_flight_launch import forefoot_ready, just_lifted
    from go2_gen2_stand_trim import StandTrim, LEG_ORDER, wrench


class TurnTracker:
    """Accumulate one gait cycle of admitted forward turns, excluding braking."""

    def __init__(self):
        self.samples = deque(maxlen=48)
        self.adjust = np.zeros(3)

    def command(self, u, s):
        if not (u[0] > 0 and not u[1] and u[2]):
            self.samples.clear()
            self.adjust.fill(0.)
            return u
        yaw = s.rpy[0, 2]
        vx = s.world_velocity[0, :2] @ np.array([np.cos(yaw), np.sin(yaw)])
        self.samples.append([vx, 0., s.omega[0, 2]])
        if len(self.samples) == self.samples.maxlen:
            error = u - np.mean(self.samples, axis=0)
            self.adjust = np.clip(.995*self.adjust + .01*error, -.05, .05)
        return u + self.adjust


def rear_supported(warm):
    """Freeze the stance convention from the last 200 ms before departure."""
    if warm.shape != (120, 52) or not np.isfinite(warm).all():
        raise ValueError("missing observed pre-departure support")
    load = warm[-20:, 6:10]
    return bool(load[:, 2:].sum() >= .32*max(1., load.sum()))


class SettlingTrim(StandTrim):
    """Ramp preload during the first landing while all four feet carry weight."""

    def apply(self, s):
        load = s.loads[0]
        speed = np.linalg.norm(s.world_velocity[0])
        rate = np.linalg.norm(s.omega[0])
        if not np.isfinite(np.r_[load, speed, rate, s.rpy[0, 1]]).all():
            raise ValueError("invalid hold observation")
        if load.min() <= 5. or speed >= .10 or rate >= .30:
            self.age = 0
            return np.zeros(12)
        self.age = min(self.age+1, 10)
        scale = min(1., (.10-speed)/.065, (.30-rate)/.15, (load.min()-5.)/10.)
        err = float(s.rpy[0, 1]) - self.pitch
        excess = np.sign(err)*max(0., abs(err)-np.deg2rad(.35))
        moment = np.clip(150.*excess, -1.6, 1.6)
        if not moment:
            return np.zeros(12)
        gain = 1. + .5625*np.clip((abs(np.rad2deg(err))-.70)/.30, 0., 1.)
        arms = s.rot[0].apply(s.feet[0]-s.pos[0])
        force = gain*wrench(arms, load, 0, np.array([0., moment/16., 0.]))
        q = s.q[0, LEG_ORDER].reshape(4, 3)
        delta = (_reaction_torque(q, force)/self.kp).ravel()
        return (scale*self.age/10.)*delta*min(1., .005/max(1.e-12, abs(delta).max()))


class LastStep(LoadedFinish):
    """Shorten a final forefoot swing on a weakening diagonal support."""

    def _advance(self, s):
        super()._advance(s)
        if (len(self.done) == 3 and self.leg in (0, 1) and self.step == 0
                and 5. < s.loads[0, 3-self.leg] < 15.
                and s.rpy[0, 1]-self.level[1] > .035 and s.omega[0, 1] > 0.):
            span = np.linalg.norm(self.targets[self.leg, :2]-self.lift[:2])
            self.swing_ticks = min(self.swing_ticks, max(8, int(np.ceil(100.*span/1.05))))


class MeasuredTransfer(RepairFinish, LastStep):
    """RepairFinish._transfer advances LastStep before choosing a new tripod."""
    front_capture = True
    retry_front = True
    flight_blend = 0.
    gen2_diagonal_catch = False
    gen2_flight_launch = False
    gen2_flight_ease = False
    launch_threshold = 1.

    def prepare_release(self, s):
        super().prepare_release(s)
        self.ease_release = False
        if not (self.swing_window and self.verify_departure and self.variant == "transfer"):
            return
        yaw = s.rpy[0, 2]
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        speed = s.world_velocity[0, :2] @ forward
        if speed < .50:
            return
        dx = (s.feet[0, :, :2]-s.pos[0, :2]) @ forward - self.ref["feet"][:, 0]
        fore = int(np.argmin(dx[:2]))
        hind = 3-fore
        other = [fore ^ 1, hind ^ 1]
        # An airborne diagonal must finish swinging before it can brake.
        if (max(s.loads[0, [fore, hind]]) <= 5. and min(s.loads[0, other]) > 5.
                and max(dx[fore], dx[hind]) < 0. and min(dx[other]) > 0.):
            self.flight_blend = float(np.clip(-dx[fore]/(.10*speed), 0., 1.))
            if ((self.gen2_flight_launch or self.gen2_flight_ease)
                    and self.flight_blend >= self.launch_threshold and just_lifted(s, fore)):
                if self.gen2_flight_launch:
                    self.departing = [fore, hind]
                else:
                    self.ease_release = True

    def ramp_factor(self, elapsed_ticks):
        if not self.release_offset and self.flight_blend:
            remaining = 1. - np.clip(elapsed_ticks/24., 0., 1.)
            return remaining**(self.power - self.flight_blend*max(0., self.power-3.))
        return super().ramp_factor(elapsed_ticks)

    def _transfer(self, s):
        super()._transfer(s)
        if (self.guarded and not self.done and self.leg is not None and self.leg >= 2
                and self.step == 0 and self.front_ticks == 10 and self.swing_ticks == 12):
            f = np.array([np.cos(self.attitude[2]), np.sin(self.attitude[2])])
            reach = (s.feet[0, :2, :2]-s.pos[0, :2]) @ f
            span = np.linalg.norm(self.targets[self.leg, :2]-self.lift[:2])
            if (f @ s.world_velocity[0, :2] > .10 and span <= .05
                    and reach.max() < self.ref["feet"][:2, 0].mean()):
                self.swing_ticks = self.front_ticks
            elif self.gen2_diagonal_catch:
                if __package__:
                    from .go2_gen2_diagonal_catch import urgent_diagonal
                else:
                    from go2_gen2_diagonal_catch import urgent_diagonal
                if urgent_diagonal(self, s, f, reach, span):
                    self.swing_ticks = self.front_ticks


class _DiagonalTransfer(MeasuredTransfer):
    """Use the 218/220 catch after the standard support checks."""
    gen2_diagonal_catch = True


class _LaunchTransfer(MeasuredTransfer):
    """Complete a just-started swing within the original 24-tick ramp."""
    gen2_flight_launch = True

    def observe_release(self, age, s):
        # A pair airborne at release would pass the usual unloading check
        # immediately. Its forefoot still needs to move ahead of the trunk.
        if self.flight_blend < self.launch_threshold or self.departing is None:
            return super().observe_release(age, s)
        self.release_offset = min(age, self.swing_window)
        fore = self.departing[0]
        if age >= self.swing_window or forefoot_ready(s, fore, self.ref["feet"][fore, 0]):
            self.departing = None


class _DiagonalLaunchTransfer(_LaunchTransfer):
    gen2_diagonal_catch = True


class _GroundSpan:
    """Limit the common floor correction once each foot has carried load."""

    blend = 0.

    def settle(self, ticks, profile):
        # Four loaded placements precede this phase. Only fade the stale
        # ground target. Measured loads still determine Stand admission.
        duration, fraction = profile
        self.blend = fraction * _ease((ticks - 4) / duration)

    def apply(self, sample, adjust):
        limit = (np.ptp(sample.feet[0, :, 2]) + .002) * (1. - self.blend)
        radius = np.linalg.norm(adjust, axis=1).max()
        return adjust if radius <= limit else adjust*(limit/radius)


class Bound308Transfer(_DiagonalLaunchTransfer):
    """Keep the outgoing pair for a fraction of the original launch window."""
    launch_threshold = .8
    launch_pair = None

    def _capture_time(self):
        # The original worker promoted the scalar height before division.
        # NumPy 2 keeps it in float32, moving the capture center by one ULP.
        return np.sqrt(float(self.origin[2])/9.81)

    def prepare_release(self, s):
        super().prepare_release(s)
        if self.departing is not None and self.flight_blend >= self.launch_threshold:
            # Remember the pair after observe_release clears departing. The
            # same release event owns the later four-foot floor correction.
            self.launch_pair = self.departing
            fraction = np.clip((self.flight_blend-.8)/.2, 0., 1.)
            self.swing_window = max(1, int(np.ceil(self.swing_window*fraction)))

    def _place(self, s):
        if (self.launch_pair is not None and len(self.done) == 4 and self.phase == "settle"
                and getattr(self, "floor_return", None) is None):
            self.floor_return = _GroundSpan()
        return super()._place(s)


class _WaitForDiagonal(LastStep):
    """Apply the joint413 wait before RepairFinish considers a different leg."""

    def _advance(self, s):
        super()._advance(s)
        if (not self.guarded or self.done or self.leg not in (2, 3)
                or self.step or getattr(self, "diagonal_wait", 0) >= 4):
            return
        yaw = s.rpy[0, 2]
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        reach = (s.feet[0, :2, :2]-s.pos[0, :2]) @ forward
        if (s.rpy[0, 1] > np.deg2rad(4.) and forward @ s.world_velocity[0, :2] > .10
                and reach.max() < self.ref["feet"][:2, 0].mean()
                and reach[self.leg-2]+.02 < reach[3-self.leg]):
            self.diagonal_wait = getattr(self, "diagonal_wait", 0)+1
            self.held_transfers += 1
            self.leg = None
            self.phase = "transfer"


class DiagonalWaitTransfer(Bound308Transfer, _WaitForDiagonal):
    """Opt-in replay of the guarded initial choice, inside the original budget."""

    def observe_release(self, age, s):
        pair = self.departing
        super().observe_release(age, s)
        if (pair is not None and self.departing is None and self.launch_pair is None
                and self.verify_departure and age < min(3, self.launch_limit)):
            # The measured controller keeps a short outgoing forefoot moving
            # through tick three, even if unloading completed one tick earlier.
            yaw = s.rpy[0, 2]
            axis = np.array([np.cos(yaw), np.sin(yaw)])
            reach = (s.feet[0, pair[0], :2]-s.pos[0, :2]) @ axis
            if reach < .5*self.ref["feet"][pair[0], 0] and axis @ s.world_velocity[0, :2] > .5:
                self.departing = pair


class FrameAlignedTransfer(DiagonalWaitTransfer):
    """Offline comparison of 100 Hz unload confirmation and 50 Hz CTS input.

    Two consecutive unloading samples may complete between CTS dispatches.
    Only after confirmation, taper from the last full CTS frame. The recorded
    confirmation tick and the position controller's 24-tick deadline stay fixed.
    """

    def __init__(self, ref, stand, variant, *, release_tick=None):
        super().__init__(ref, stand, variant)
        if release_tick is not None and (type(release_tick) is not int or release_tick < 0):
            raise ValueError("expected the absolute physical release tick")
        self._release_tick = release_tick
        self._ramp_origin = None
        self._reach_wait = False

    def prepare_release(self, s, *, release_tick=None):
        if release_tick is not None:
            if (type(release_tick) is not int or release_tick < 0
                    or self._release_tick is not None and self._release_tick != release_tick):
                raise ValueError("invalid or conflicting physical release tick")
            self._release_tick = release_tick
        if self._release_tick is None:
            raise ValueError("missing physical release tick")
        super().prepare_release(s)

    def observe_release(self, age, s):
        # Flight and timeout use their original controller. A single unloaded
        # sample cannot authorize a change even at the end of the window.
        confirmed = (self.verify_departure and self.departing is not None
                     and self.flight_blend < self.launch_threshold
                     and self.pair_unloaded and age < self.launch_limit
                     and s.loads[0, self.departing].max() <= 5.)
        super().observe_release(age, s)
        if confirmed:
            if self.departing is not None:
                # Unloading already finished. The extra hold protects forefoot
                # travel and must not be charged against the taper interval.
                self._reach_wait = True
            elif not self._reach_wait and (self._release_tick+age) % 2:
                self._ramp_origin = age-1

    def ramp_factor(self, elapsed_ticks):
        if self._ramp_origin is None or elapsed_ticks <= self.release_offset:
            return super().ramp_factor(elapsed_ticks)
        duration = 24-self._ramp_origin
        x = np.clip((elapsed_ticks-self._ramp_origin)/duration, 0., 1.)
        return (1.-x)**max(1., self.power*duration/24.)


def prepare_forward_release(controller, sample, tick):
    """Bind the actual stop event in both the simulation and independent replay."""
    if isinstance(controller, FrameAlignedTransfer):
        controller.prepare_release(sample, release_tick=tick)
    else:
        controller.prepare_release(sample)


class _EaseTransfer(MeasuredTransfer):
    """Taper from the release tick with zero slope at both ends."""
    gen2_flight_ease = True
    ease_release = False

    def ramp_factor(self, elapsed_ticks):
        if not self.ease_release:
            return super().ramp_factor(elapsed_ticks)
        t = np.clip(elapsed_ticks/24., 0., 1.)
        return (1.-t)**2 * (1.+2.*t)


class _DiagonalEaseTransfer(_EaseTransfer):
    gen2_diagonal_catch = True


_SEARCH_TICKS = {"half": 1, "full": 2, "catch3": 3, "catch4": 4}
_FLOOR_RELEASE = {"partial12": (12, .85), "full24": (24, 1.)}


@lru_cache(maxsize=16)
def _position_clock(clock, pending=False, debit=False, search=None, release=None,
                    launch=None, catch=None, margin=False, bearing=False, lead=0, damping=False,
                    recenter=False, recheck=False, floor=False, fore_reserve=False, trunk=False,
                    damp_hold=False, measured=False, drift=False):
    # Historical worker bundles do not include the optional placement study.
    if __package__:
        from .go2_gen2_tripod_shift import DiagonalPlacement
    else:
        from go2_gen2_tripod_shift import DiagonalPlacement
    if recheck:
        if __package__:
            from .go2_gen2_final_support import recheck_support
            from .go2_gen2_tripod_shift import tripod_shift
        else:
            from go2_gen2_final_support import recheck_support
            from go2_gen2_tripod_shift import tripod_shift
    transfer = FrameAlignedTransfer if clock == "cts" else DiagonalWaitTransfer
    if drift:
        if __package__:
            from .go2_gen2_loaded_release import account_for_drift
        else:
            from go2_gen2_loaded_release import account_for_drift
    if trunk:
        if __package__:
            from .go2_gen2_loaded_release import limit_trunk_advance, reserved_stance, hold_damping
        else:
            from go2_gen2_loaded_release import limit_trunk_advance, reserved_stance, hold_damping
    if fore_reserve:
        if __package__:
            from .go2_gen2_loaded_release import keep_departure
        else:
            from go2_gen2_loaded_release import keep_departure
    if launch is not None or catch is not None or margin or bearing:
        if __package__:
            from .go2_gen2_loaded_release import bound_launch, first_placement, initial_hind_load
        else:
            from go2_gen2_loaded_release import bound_launch, first_placement, initial_hind_load
    if damping:
        if __package__:
            from .go2_gen2_hind_damping import allow_hind_damping, hind_damping
        else:
            from go2_gen2_hind_damping import allow_hind_damping, hind_damping
    if recenter:
        if __package__:
            from .go2_gen2_catch_center import catch_center
        else:
            from go2_gen2_catch_center import catch_center

    class Placement(DiagonalPlacement, transfer):
        gen2_floor_reach = floor

        def prepare_release(self, s, **kwargs):
            super().prepare_release(s, **kwargs)
            self.pending_rear_contact = pending
            if fore_reserve and keep_departure(self, s):
                self.planted_brake = False
                return
            if launch is not None:
                self.planted_brake = bound_launch(self, s.loads[0], launch, lead)

        def ramp_factor(self, elapsed_ticks):
            # Keep the release sample and the position handoff on their
            # original ticks. Only a loaded pair can advance the taper.
            if elapsed_ticks > 0:
                elapsed_ticks += getattr(self, "brake_lead", 0)
            return super().ramp_factor(elapsed_ticks)

        def _transfer(self, s):
            super()._transfer(s)
            if catch is not None or margin:
                first_placement(self, s, catch, margin)
            if recenter:
                catch_center(self, s)

        def _stance(self, tick):
            local = super()._stance(tick)
            return reserved_stance(self, tick, local) if trunk else local

        def command(self, s, tau):
            goal = super().command(s, tau)
            if damp_hold:
                return hold_damping(self, s, goal, _reaction_torque, LEG_ORDER)
            return goal

        def _swing(self, s, tick, dt):
            width = getattr(self, "catch_width", None)
            if self.done or not width:
                return super()._swing(s, tick, dt)
            target = LoadedFinish._swing(self, s, tick, dt)
            phase = tick / self.swing_ticks
            old = _ease((phase-.15)/.68)
            new = _ease((phase-.5)/width+.5)
            span = self.targets[self.leg, :2]-self.lift[:2]
            target += s.rot[0].apply(np.r_[(new-old)*span, 0.])
            if self.landing_gain and s.loads[0, self.leg] <= 5.:
                fraction = _ease((self.step/self.swing_ticks-.5)/width+.5)
                error = self.lift[:2]+fraction*span-s.feet[0, self.leg, :2]
                lead = min(self.landing_gain, .012/max(np.linalg.norm(error), 1.e-9))
                target += s.rot[0].apply(np.r_[error*lead, 0.])
            return target

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._preloaded = 0
            self._rebounding = False

        def _place(self, s):
            if damping and self.age == 0:
                # A zero release offset alone does not prove a loaded launch.
                self.hind_damping_enabled = (getattr(self, "planted_brake", False)
                                             and allow_hind_damping(self, s))
            if (release and len(self.done) == 4 and self.phase == "settle"
                    and hasattr(self, "search_hind")):
                if getattr(self, "floor_return", None) is None:
                    self.floor_return = _GroundSpan()
                self.ground_ticks = getattr(self, "ground_ticks", 0) + 1
                self.floor_return.settle(self.ground_ticks, _FLOOR_RELEASE[release])
            goal = super()._place(s)
            if search is None or not self.guarded or self.age == 0:
                return goal
            if __package__:
                from .go2_gen2_landing_preload import search_load
            else:
                from go2_gen2_landing_preload import search_load
            # The initial reserve expires before the first landing. Search
            # starts only after two landings and has its own joint limit.
            reserve = initial_hind_load(self, s) if bearing else 0.
            load = search_load(self, s)
            if damping and self.hind_damping_enabled:
                goal = goal + hind_damping(self, s, _reaction_torque, LEG_ORDER)
            if not reserve and not load:
                return goal
            force = np.zeros((4, 3))
            if reserve:
                force[self.bearing_hind, 2] = -reserve
            else:
                force[self.search_hind, 2] = -load
            joints = s.q[0, LEG_ORDER].reshape(4, 3)
            delta = _reaction_torque(joints, s.rot[0].apply(force))/self.kp
            return goal + (delta if reserve else np.clip(delta, -.035, .035))

        def _advance(self, s):
            super()._advance(s)
            if debit and getattr(self, 'pending_rear_contact', None) == 'pair':
                if __package__:
                    from .go2_gen2_landing_preload import debit_forefoot_wait
                else:
                    from go2_gen2_landing_preload import debit_forefoot_wait
                debit_forefoot_wait(self, s, _SEARCH_TICKS.get(search, 1))
            if recheck:
                recheck_support(self, s, tripod_shift)
            if trunk:
                limit_trunk_advance(self, s, measured=measured)
            if drift:
                account_for_drift(self, s)
            if not self.guarded or len(self.done) != 4:
                return
            # A light toe on the first quiet sample can still be rebounding.
            # Keep the original placement corrections until four loaded samples.
            lightest = np.min(s.loads)
            self._preloaded = self._preloaded+1 if lightest > 15. else 0
            if self._preloaded >= 4:
                self._rebounding = False
            elif self.hold and lightest <= 10.:
                self._rebounding = True
            if self.hold and self._rebounding:
                self.hold = False
                self.phase = "settle"

    return Placement


def transfer_class(case):
    """Select the same transfer for every restart and for offline replay."""
    loaded = case.get("gen2_stage_two") is True
    catch = case.get("gen2_diagonal_catch", False)
    launch = case.get("gen2_flight_launch", False)
    ease = case.get("gen2_flight_ease", False)
    bound = case.get("gen2_bound308", False)
    for key, choices in (("gen2_planted_ticks", (0, 2)), ("gen2_reach_ticks", (10, 11)),
                         ("gen2_brake_lead", (1, 2)), ("gen2_hind_damping", (True,)),
                         ("gen2_catch_center", (True,)), ("gen2_final_support", (True,)),
                         ("gen2_floor_reach", (True,)), ("gen2_fore_reserve", (True,)),
                         ("gen2_trunk_reserve", (True,)), ("gen2_hold_damping", (True,)),
                         ("gen2_measured_reserve", (True,)),
                         ("gen2_transfer_drift", (True,)),
                         ("gen2_margin_choice", (True,)), ("gen2_bearing_hind", (True,))):
        if key in case and (type(case[key]) is not type(choices[0]) or case[key] not in choices
                            or case.get("gen2_floor_release") != "partial12"
                            or case.get("gen2_hind_search") != "full"):
            raise ValueError("invalid loaded release option " + key)
    if "gen2_brake_lead" in case and case.get("gen2_planted_ticks") != 0:
        raise ValueError("brake lead requires immediate planted release")
    if "gen2_transfer_drift" in case and case.get("gen2_measured_reserve") is not True:
        raise ValueError("transfer drift requires a measured reserve")
    if "gen2_measured_reserve" in case and case.get("gen2_hold_damping") is not True:
        raise ValueError("measured reserve requires damped trunk return")
    if "gen2_hold_damping" in case and case.get("gen2_trunk_reserve") is not True:
        raise ValueError("hold damping requires the loaded trunk return")
    if "gen2_trunk_reserve" in case and (case.get("gen2_brake_lead") != 1
            or case.get("gen2_bearing_hind") is not True or any(k in case for k in
                ("gen2_fore_reserve", "gen2_floor_reach", "gen2_final_support",
                 "gen2_catch_center", "gen2_hind_damping"))):
        raise ValueError("trunk reserve requires the loaded brake alone")
    if "gen2_fore_reserve" in case and (case.get("gen2_brake_lead") != 1
            or case.get("gen2_bearing_hind") is not True or any(k in case for k in
                ("gen2_floor_reach", "gen2_final_support", "gen2_catch_center", "gen2_hind_damping"))):
        raise ValueError("forefoot reserve requires the loaded brake alone")
    if "gen2_floor_reach" in case and (case.get("gen2_brake_lead") != 1
            or case.get("gen2_bearing_hind") is not True
            or any(k in case for k in ("gen2_final_support", "gen2_catch_center", "gen2_hind_damping"))):
        raise ValueError("floor reach requires the loaded brake alone")
    if "gen2_final_support" in case and (case.get("gen2_planted_ticks") != 0
            or case.get("gen2_bearing_hind") is not True or "gen2_catch_center" in case
            or "gen2_hind_damping" in case):
        raise ValueError("support recheck requires planted release and hind preload alone")
    if "gen2_hind_damping" in case and (case.get("gen2_planted_ticks") != 0
            or case.get("gen2_bearing_hind") is not True):
        raise ValueError("hind damping requires immediate planted release and hind preload")
    if "gen2_catch_center" in case and (case.get("gen2_planted_ticks") != 0
            or case.get("gen2_bearing_hind") is not True or "gen2_hind_damping" in case):
        raise ValueError("catch center requires planted release with hind preload alone")
    if "gen2_floor_release" in case and (
            case.get("gen2_hind_search") not in ("full", "catch3")
            or case["gen2_floor_release"] not in tuple(_FLOOR_RELEASE)):
        raise ValueError("floor release requires a supported hind search")
    if "gen2_hind_search" in case and (case.get("gen2_debit_wait") is not True
            or case["gen2_hind_search"] not in tuple(_SEARCH_TICKS)):
        raise ValueError("hind search requires a measured forefoot wait")
    if "gen2_debit_wait" in case and (
            case["gen2_debit_wait"] is not True or case.get("gen2_pending_rear_contact") != "pair"):
        raise ValueError("forefoot wait requires paired rear support")
    if "gen2_pending_rear_contact" in case and (
            (case["gen2_pending_rear_contact"] is not True and case["gen2_pending_rear_contact"] != "pair")
            or case.get("gen2_brake_clock") != "cts"):
        raise ValueError("pending rear contact requires the CTS brake clock")
    if "gen2_brake_clock" in case:
        if (bound is not True or case["gen2_brake_clock"] not in ("physical", "cts")
                or case.get("gen2_route")):
            raise ValueError("brake clock requires the fixed bound308 transfer")
    if bound is not False:
        law = case.get("event_stop")
        if (bound is not True or not loaded or case.get("path", "D2") != "D2"
                or launch is not False or ease is not False
                or case.get("gen2_diagonal_catch", True) is not True
                or not isinstance(law, dict) or law.get("mode") != "transfer"
                or law.get("front_pair") or law.get("transition_finish") or law.get("three_axis")
                or law.get("verify_departure") is not True
                or type(law.get("swing_window")) is not int or not 1 <= law["swing_window"] <= 6):
            raise ValueError("bound308 requires its own loaded D2 diagonal transfer")
        if "gen2_brake_clock" in case:
            return _position_clock(case["gen2_brake_clock"], case.get("gen2_pending_rear_contact", False),
                                   case.get("gen2_debit_wait", False), case.get("gen2_hind_search"),
                                   case.get("gen2_floor_release"), case.get("gen2_planted_ticks"),
                                   case.get("gen2_reach_ticks"), case.get("gen2_margin_choice", False),
                                   case.get("gen2_bearing_hind", False), case.get("gen2_brake_lead", 0),
                                   case.get("gen2_hind_damping", False), case.get("gen2_catch_center", False),
                                   case.get("gen2_final_support", False), case.get("gen2_floor_reach", False),
                                   case.get("gen2_fore_reserve", False), case.get("gen2_trunk_reserve", False),
                                   case.get("gen2_hold_damping", False), case.get("gen2_measured_reserve", False),
                                   case.get("gen2_transfer_drift", False))
        return Bound308Transfer
    if catch is False and launch is False and ease is False:
        return MeasuredTransfer if loaded else RepairFinish
    law = case.get("event_stop")
    if (any(type(flag) is not bool for flag in (catch, launch, ease))
            or not loaded or not isinstance(law, dict)
            or law.get("front_pair") or law.get("transition_finish")):
        raise ValueError("diagonal catch, flight launch and flight ease require the loaded D2 transfer")
    if launch and ease:
        raise ValueError("flight launch and flight ease are mutually exclusive")
    if launch:
        return _DiagonalLaunchTransfer if catch else _LaunchTransfer
    if ease:
        return _DiagonalEaseTransfer if catch else _EaseTransfer
    return _DiagonalTransfer
