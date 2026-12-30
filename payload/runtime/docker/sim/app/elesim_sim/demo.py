"""Sim-only D100 scene. No Robot discovery, device data or mock attachment."""
from __future__ import annotations

from collections import deque
import hashlib
from pathlib import Path

import numpy as np

from elesim_protocol import ControlU, control_u_to_sim_q
from elesim_protocol.exhibition import (
    D100_FORWARD, D100_OUTBOUND, D100_RETURN, D100_STILL_FROM, D100_XY, MAX_MEASUREMENT_AGE_S,
)
from elesim_protocol.timed_arm import validate

from .control_state import SimulationStateSource
from .simulation.hold_evaluation import HoldEvaluation, array


def load_d100(path=Path(__file__).with_name("upright_332.f32")):
    """Load only the immutable commands certified independently by Pilot."""
    data = path.read_bytes()
    if len(data) != 16 * D100_OUTBOUND or hashlib.sha256(data).hexdigest() != D100_FORWARD:
        raise ValueError("Unverified D100 simulation path")
    commands = np.frombuffer(data, dtype="<f4").reshape(D100_OUTBOUND, 4)
    reverse = np.ascontiguousarray(commands[::-1])
    if hashlib.sha256(reverse.tobytes()).hexdigest() != D100_RETURN:
        raise ValueError("Unverified D100 return")
    return commands, reverse[-D100_STILL_FROM:]


class DemoEvaluation(HoldEvaluation):
    """Observe the free cylinder through the *whole* cycle, including release."""

    def reset(self, ident):
        super().reset(ident)
        self.best_hold = 0.
        self.held = False
        self.release_ticks = 0
        self.peak_clearance = 0.
        self.held_fraction = self.held_slip = 0.
        self.arm_contact = False

    def _object_contacts(self, values, *args):
        # Require *all* loaded arm contacts to disappear, including faces
        # too weak to count as grip evidence and the camera side.
        keep = np.asarray(values["valid_mask"]).reshape(-1).astype(bool)
        force = np.linalg.norm(values["force_a"].reshape(-1, 3), axis=1)
        links_a = values["link_a"].reshape(-1)
        links_b = values["link_b"].reshape(-1)
        self.arm_contact = any(
            int(links_a[i]) in self.robot_links or int(links_b[i]) in self.robot_links
            for i in np.flatnonzero(keep & (force > 1e-4))
        )
        return super()._object_contacts(values, *args)

    def sample(self, robot, obj, actual, command, dt, measured_joints=None, solved=None):
        # On CPU the evaluator uses synchronous entity getters before the
        # physics thread restores any ideal joint or advances the scene.
        quat = array(obj.get_quat() if solved is None else solved[0][3]).reshape(4)
        upright = float(1. - 2.*(quat[1]**2 + quat[2]**2))
        if not np.isfinite(upright):
            raise RuntimeError("Invalid cylinder orientation")
        self.tilt = float(np.rad2deg(np.arccos(np.clip(upright, -1, 1))))
        return super().sample(robot, obj, actual, command, dt, measured_joints, solved)

    def update(self, **frame):
        result = super().update(**frame)
        self.peak_clearance = max(self.peak_clearance, frame["clearance"])
        self.best_hold = max(self.best_hold, result["hold_s"])
        if result["success"] and not self.held:
            self.held_fraction = result["contact_fraction"]
            self.held_slip = result["slip_m"]
            self.held = True
        released = (self.held and frame["floor"] and not self.arm_contact
                    and abs(frame["clearance"]) < .005 and self.tilt < 5. and not self.fault)
        self.release_ticks = self.release_ticks + 1 if released else 0
        result.update(
            held=self.held, best_hold_s=self.best_hold, peak_clearance_m=self.peak_clearance,
            held_fraction=self.held_fraction, held_slip_m=self.held_slip,
            floor=bool(frame["floor"]), contact=self.arm_contact, tilt_deg=self.tilt,
            released=self.release_ticks * frame["dt"] >= .2,
        )
        return result


class DemoSimState(SimulationStateSource):
    """Only the isolated Sim-only graph may load this motion-capable scene."""

    sim_only = True
    evaluation_type = DemoEvaluation

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._outbound, self._return = load_d100()
        self.samples = deque(maxlen=32)
        self._needs_reset = False
        self._resetting = False

    def set_scene(self, scene, leg_indices):
        # Reapply the standing targets because Genesis scene.reset() also
        # resets the legs. The cylinder stays dynamic after this one placement.
        entity = scene.go2_entity
        scene.spawn_control = ControlU(240., 180., 10., 10.)
        self.seed_estimate_q(control_u_to_sim_q(scene.spawn_control, self.mapping))
        entity.set_dofs_kp(np.full(12, 90.), dofs_idx_local=leg_indices)
        entity.set_dofs_kv(np.full(12, 6.), dofs_idx_local=leg_indices)
        self.legs = leg_indices
        scene.set_mock_object_pose("cylinder_100mm", (*D100_XY, .55), (0., 0., 0.))
        with self._lock:
            self._resetting = self._needs_reset = self._claw_closed = self._torque_enabled = False
            self._hold_report = {}
            self._timed_report = {}
            self._final_sample_pending = False
            self.samples.clear()
        print("[demo] D100 free cylinder placed. Sim torque off", flush=True)

    def control_feedback(self):
        with self._lock:
            return dict(super().control_feedback(), demo_reset_required=self._needs_reset,
                        demo_resetting=self._resetting, demo_reset_id=self._sim_reset_seq)

    def observe_stamp(self, stamp):
        with self._lock:
            if not self._resetting and (not self.samples or self.samples[-1] < stamp):
                self.samples.append(stamp)

    def revoke_control(self):
        with self._lock:
            super().revoke_control()
            self.samples.clear()
            self._torque_enabled = False

    def apply_command(self, payload):
        with self._lock:
            command = payload.get("command")
            keys = set(payload)
            if command in ("estop", "torque_off"):
                return super().apply_command(payload)
            if self._resetting:
                raise ValueError("Sim is resetting")
            timed = payload.get("timed_arm")
            if command == "sim_reset" and keys == {"command"}:
                if self._torque_enabled or self._timed_arm or self._final_sample_pending:
                    raise ValueError("Turn Sim torque off before resetting")
                self._resetting = True
                return super().apply_command(payload)
            if self._needs_reset and timed is None:
                raise ValueError("Reset Sim before the next demonstration")
            if command == "torque_on" and keys == {"command", "resume"} and payload["resume"] is False:
                return super().apply_command(payload)
            if command != "target" or not self._torque_enabled:
                raise ValueError("Enable Sim torque before moving")
            if not ((timed is not None and keys == {"command", "timed_arm"})
                    or (keys == {"command", "source", "q"} and payload["source"] == "slider")
                    or (keys == {"command", "source", "claw_closed"} and payload["source"] == "target")):
                raise ValueError("Only fixed D100 and manual arm controls are enabled")
            return super().apply_command(payload)

    def _accept_timed(self, raw):
        if raw.get("operation") in {"keepalive", "cancel"}:
            return super()._accept_timed(raw)
        if raw.get("operation") != "start_d100" or self._needs_reset:
            raise ValueError("Place a fresh D100 cylinder with Reset Sim")
        cycle = validate(raw)
        if (cycle["sample_s"] not in self.samples
                or not 0 <= self.clock() - cycle["sample_s"] <= MAX_MEASUREMENT_AGE_S):
            raise ValueError("Stale D100 simulation sample")
        if (self.arm_clearance is None or self._physics_profile.get("dt_s") != .01
                or self._physics_profile.get("substeps") != 4):
            raise ValueError("Fixed D100 requires the calibrated simulation profile")
        # Enforce the original one-way actuator/travel/clearance checks.
        # The return is a strict subset in reverse, with no new transitions.
        super()._accept_timed(dict(id=cycle["id"], operation="start_hug", q=self._outbound.tolist(), dt_s=.01))
        commands = self._timed_arm["commands"]
        both = np.concatenate((commands, self._return))
        self._timed_arm["commands"] = both
        self._timed_report["duration_s"] = .01 * (len(both) - 1)
        self._needs_reset = True
        print(f"[demo] D100 started id={cycle['id']} samples={len(both)}", flush=True)
