"""Research Home controller handover for the paired R trials.

This module leaves the archived RHome comparator, model and its clocks intact.
The trial runner starts both arms of a pair with the same Regression.prepare().
"""
from pathlib import Path

import numpy as np

if __package__:
    from .go2_compound_regression import DIAGONAL, JOINT, LEG, Regression, regression_cases
else:
    from go2_compound_regression import DIAGONAL, JOINT, LEG, Regression, regression_cases


def previous_action(actions, source, wait, half):
    """Return the 50 Hz action driving the final 10 ms interval before entry."""
    if half not in (0, 1) or wait < 0 or source not in (1, 2):
        raise ValueError("invalid recorded CTS entry")
    i = wait - 1 + half
    if not 0 <= i < len(actions):
        raise ValueError("no preceding CTS action")
    a = np.asarray(actions[i, source - 1])
    if a.shape != (12,) or not np.isfinite(a).all():
        raise ValueError("invalid recorded CTS action")
    return a.copy()


def inherited_pose(q, dq, old_goal, bounds, kp=50., kd=.79):
    """Preserve the CTS PD effort at the change of gains, before interpolation."""
    q, dq, old_goal = (np.asarray(x, dtype=float) for x in (q, dq, old_goal))
    if (q.shape[-1] != 12 or dq.shape != q.shape or old_goal.shape[-1] != 12
            or not all(np.isfinite(x).all() for x in (q, dq, old_goal))):
        raise ValueError("expected 12 finite joint states")
    return np.clip(q + (20. * (old_goal - q) + (kd - .5) * dq) / kp, *bounds)


def configure_case(case, path="RFixed", *, arm=False, lateral_moment=.75,
                   lateral_tail=None, research_samples=True, landing=None, diagonal=None,
                   shift_return=None, shear=None, last_contact=None, receive_mm=None):
    """Select one family of controllers without conditioning on evaluation labels."""
    if case.get("suite") != "R" or path == "RHome":
        raise ValueError("need a separate Home repair candidate")
    return {**case, "path": path, "name": case["name"].replace("-RHome-", f"-{path}-"),
            "r_home": True, "repair_home": True, "finish": False,
            "r_research_arm": arm, "r_lateral_moment": lateral_moment,
            "r_lateral_tail": lateral_tail, "r_research_samples": research_samples,
            "r_landing": landing, "r_diagonal": diagonal, "r_shift_return": shift_return, "r_shear": shear, "r_last_contact": last_contact,
            "r_receive_mm": receive_mm,
            "boot": True, "group": "R"}


def candidates(path="RFixed", keys=None, **options):
    """Host-side only. Preserve complete original R scenario construction."""
    return [configure_case(case, path, **options)
            for case in regression_cases("RHome", "full", keys)]


class _LoadedServo:
    """The original forward contact servo observes the first *solved* step.

    The single-scene port seeds its queue with two copies of the entry sample.
    This must not inject a yaw moment before the first solve or initialize the
    angular acceleration filter from a duplicated sample.
    """
    def __init__(self, regulator):
        self.regulator = regulator

    def set_target(self, tick, delta, active):
        self.regulator.set_target(tick, delta, active)

    def __call__(self, substep, q):
        reg = self.regulator
        if reg.tick == 0 and substep == 0:
            return reg.base.feed + reg.extra
        return reg(substep, q)


def _forward_feedback(policy):
    """Preserve the original 32-bit action and measured quaternion interface."""
    original = policy.track

    def track(tick, quat, h, command):
        policy.quat = quat.astype(np.float32)
        measured = policy.samples.body
        measured[-1] = measured[-1].astype(np.float32)
        return original(tick, policy.quat, h, command.astype(np.float32))

    policy.track = track
    policy.servo = _LoadedServo(policy.servo)


class RepairRegression(Regression):
    """Keep the established policy branches and repair the warm-start ports."""
    def __init__(self, case, gait):
        super().__init__(case, gait)
        if not self.home or case["path"] == "RHome":
            raise ValueError("repair branch requires its own explicit policy path")
        self.cts_action = None
        self.anchor = np.empty(0)
        self.anchor_old = np.empty(0)
        self.brake_signature = np.empty(0)
        self.signature_distances = np.empty(0)
        self.landing = None
        self.diagonal = None
        self.shear = None

    def prepare(self):
        super().prepare()
        case = self.case
        if case["split"] != "full":
            return
        if self.key == "W":
            bank = Path(__file__).with_name("go2_home_backward_28_idle.npz")
            if not bank.is_file() and __package__:
                bank = Path(__file__).resolve().parents[2] / "evidence/curated/planning" / bank.name
            with np.load(bank, allow_pickle=False) as data:
                self.cts_action = previous_action(data["actions"], case["source"],
                                                  case["wait"], case.get("half", 0))
        elif self.key in ("PW", "PS"):
            # The archived fore-aft entry runs CTS for the complete warmup.
            # The gain used for a loaded Stand would give the wrong torque.
            self.cts_action = self.gait.action[0].copy()

    def _begin(self, s):
        from elesim_sim.robot.go2.home_gait.equations import STAND_Q
        gait = self.gait
        gait.mode = self.case["r_mode"]
        gait.entry_segment = None
        if not gait.loads:
            gait.loads.append(s.loads.copy())
        gait.begin(s)
        policy = gait.policy
        if self.key == "W":
            self.table = policy.table[:, JOINT].copy()
            if self.case["split"] == "full":
                gait.heading[:] = self.start_heading
                gait.axis[:] = [np.cos(self.start_heading), np.sin(self.start_heading)]
                gait.side[:] = [-np.sin(self.start_heading), np.cos(self.start_heading)]
                policy.h[:] = self.start_heading
            if self.cts_action is not None:
                self.anchor_old = policy.entry.copy()
                idle = STAND_Q[LEG] + .25 * self.cts_action
                policy.entry = inherited_pose(s.q[:, LEG], s.dq[:, LEG], idle,
                                              policy.bounds, policy.kp, policy.kd)
                self.anchor = policy.entry.copy()
                if self.case.get("r_research_samples"):
                    _forward_feedback(policy)
        elif self.key in ("PW", "PS") and self.cts_action is not None:
            self.anchor_old = policy.anchor.copy()
            policy.anchor = self.cts_action[None].copy()
            self.anchor = policy.anchor.copy()
        elif self.key in ("A", "D"):
            # Native lateral yaw correction is in the left gait frame.
            # Block 15 only acts after the release, ramped over 240 ms.
            policy.params = policy.params.copy()
            self.original_moment = policy.params[:, 15].copy()
            policy.params[:, 15] += float(self.case.get("r_lateral_moment", .75))

    def step(self, k, s):
        if self.key == "S" and self.case.get("r_shear") and self.case["n"] <= k < self.case["n"]+46:
            if self.shear is None:
                if __package__:
                    from .go2_repair_home_landing import BrakeShear
                else:
                    from go2_repair_home_landing import BrakeShear
                self.shear = BrakeShear(self.gait.policy, self.case["r_shear"])
            self.shear.observe(k-self.case["n"], s)
        if (k == self.case["n"] and self.key in ("PW", "PS") and
                self.case.get("r_shift_return") and self.gait.policy.hold_target is not None):
            if __package__:
                from .go2_repair_home_landing import PlantedReturn
            else:
                from go2_repair_home_landing import PlantedReturn
            self.gait.policy = PlantedReturn(self.gait.policy, self.gait, self.case["r_shift_return"])
        if self.key in DIAGONAL and self.case.get("r_diagonal") and k >= self.case["n"]:
            if self.diagonal is None:
                if __package__:
                    from .go2_repair_home_landing import DiagonalTransfer
                else:
                    from go2_repair_home_landing import DiagonalTransfer
                self.diagonal = DiagonalTransfer(self.gait.policy.brake, self.case["r_diagonal"])
            tick = k-self.case["n"]
            self.diagonal.before(tick, s)
            super().step(k, s)
            self.diagonal.after(tick)
            return
        if (self.key in ("A", "D") and k >= self.case["n"]
                and self.case.get("r_lateral_tail") is not None):
            # Separate the first catching diagonal from the final placement.
            # The original restoring moment otherwise persists into Stand.
            u = np.clip((k-self.case["n"]-37)/16., 0., 1.)
            start, end = self.case["r_lateral_moment"], self.case["r_lateral_tail"]
            self.gait.policy.params[:, 15] = self.original_moment + start+(end-start)*u*u*(3-2*u)
        if self.key in ("W", "S") and k >= self.case["n"]:
            policy = self.gait.policy
            f = policy.finish
            if k - self.case["n"] == round(float(f.get("lead_begin", f["start"])) * 100):
                self.brake_signature = np.column_stack((s.q, .08*s.dq))
                self.signature_distances = np.linalg.norm(f["signatures"]-self.brake_signature, axis=1)
            if (self.key == "W" and self.case.get("r_receive_mm")
                    and k-self.case["n"] == round(float(f["start"])*100)):
                if self.case.get("r_landing") or self.case.get("r_last_contact"):
                    raise ValueError("cannot apply two landing commands")
                if __package__:
                    from .go2_repair_home_receive import ReceiptTrajectory
                else:
                    from go2_repair_home_receive import ReceiptTrajectory
                if policy.stand is None:
                    policy.select_stand(self.gait, s)
                self.landing = ReceiptTrajectory(policy.stand,self.case["r_receive_mm"])
                policy.stand = self.landing
            if (self.key == "W" and self.case.get("r_last_contact")
                    and k-self.case["n"] == round(float(f["start"])*100)):
                if self.case.get("r_landing"):
                    raise ValueError("cannot apply two landing commands")
                if __package__:
                    from .go2_repair_home_support import LastContactTrajectory
                else:
                    from go2_repair_home_support import LastContactTrajectory
                if policy.stand is None:
                    policy.select_stand(self.gait, s)
                self.landing = LastContactTrajectory(policy.stand, self.case["r_last_contact"])
                policy.stand = self.landing
            if (self.case.get("r_landing") and
                    k - self.case["n"] == round(float(f["start"])*100)):
                if __package__:
                    from .go2_repair_home_landing import LoadTransfer
                else:
                    from go2_repair_home_landing import LoadTransfer
                if policy.stand is None:
                    policy.select_stand(self.gait, s)
                self.landing = LoadTransfer(policy.stand, self.case["r_landing"], self.signature_distances.min())
                policy.stand = self.landing
        if k != 0 or self.key not in ("W", "A", "D", "PW", "PS"):
            return super().step(k, s)

        # Begin at the measured sample. There is no extra integration or write.
        self._begin(s)
        gait = self.gait
        if gait.tick != 0 or np.max(abs(s.rpy[0, :2])) > .22:
            raise ValueError("outside Home entry envelope")
        gait.airborne_ticks = gait.airborne_ticks + 1 if np.max(s.loads) < 1 else 0
        if gait.airborne_ticks >= 10:
            raise ValueError("Home lost support")
        self.owned.append(gait.loaded_stand_target is not None)
        gait.advance(s)
        if self.key == "W":
            self.target(gait.policy.goal)
        elif self.key in ("PW", "PS"):
            self.target(gait.policy.target)

    def export(self):
        return {**super().export(), "r_anchor_before": self.anchor_old, "r_anchor": self.anchor,
                "r_cts_action": self.cts_action if self.cts_action is not None else np.empty(0),
                "r_landing": self.landing.history if self.landing else np.empty((0, 19)),
                "r_shear": self.shear.history if self.shear else np.empty((0, 9)),
                "r_diagonal": self.diagonal.history if self.diagonal else np.empty((0, 5)),
                "r_brake_signature": self.brake_signature, "r_distances": self.signature_distances}
