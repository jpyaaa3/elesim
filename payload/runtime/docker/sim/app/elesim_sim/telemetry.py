"""Genesis measurements converted to protocol-v6 DDS telemetry payloads."""

from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Any, Callable, Mapping, Optional

import numpy as np

from elesim_protocol import SimQ


class RuntimeTelemetry:
    def __init__(self, publish: Callable[[Mapping[str, Any]], None]) -> None:
        self.publish = publish
        self._stamp = None

    @contextmanager
    def frame(self):
        """Commit only after all measurements from this physics step succeed."""
        packet = {}
        sample = RuntimeTelemetry(packet.update)
        sample._stamp = (time.time(), time.monotonic())
        yield sample
        if packet:
            self.publish(packet)

    def send_actual_tip(
        self,
        actual_tip_xyz: Optional[np.ndarray],
        actual_tip_dir: Optional[np.ndarray] = None,
        *,
        arm_q: Optional[SimQ] = None,
        camera_origin: Optional[np.ndarray] = None,
        camera_look: Optional[np.ndarray] = None,
        camera_right: Optional[np.ndarray] = None,
        sim_time_s: Optional[float] = None,
        sim_wall_elapsed_s: Optional[float] = None,
        sim_realtime_factor: Optional[float] = None,
        sim_step_count: Optional[int] = None,
    ) -> None:
        if actual_tip_xyz is None and arm_q is None and camera_origin is None and sim_time_s is None:
            return
        payload: dict[str, Any] = {}
        if arm_q is not None:
            payload["q"] = [
                float(arm_q.linear_m),
                float(arm_q.roll_rad),
                float(arm_q.theta1_rad),
                float(arm_q.theta2_rad),
            ]
            payload["q_source"] = "simulated"
            payload["measurement_time_s"], payload["measurement_monotonic_s"] = (
                self._stamp or (time.time(), time.monotonic()))
        if actual_tip_xyz is not None:
            payload["actual_tip"] = self._vec3(actual_tip_xyz)
        if actual_tip_dir is not None:
            direction = np.asarray(actual_tip_dir, dtype=float).reshape(3)
            norm = float(np.linalg.norm(direction))
            if norm > 1e-9:
                payload["actual_tip_dir"] = self._vec3(direction / norm)
        for key, value in (
            ("camera_world_origin", camera_origin),
            ("camera_world_look", camera_look),
            ("camera_world_right", camera_right),
        ):
            if value is not None:
                payload[key] = self._vec3(value)
        self._add_clock(
            payload,
            sim_time_s=sim_time_s,
            sim_wall_elapsed_s=sim_wall_elapsed_s,
            sim_realtime_factor=sim_realtime_factor,
            sim_step_count=sim_step_count,
        )
        self.publish(payload)

    def send_go2_base(
        self,
        go2_entity: Any,
        *,
        sim_time_s: Optional[float] = None,
        sim_wall_elapsed_s: Optional[float] = None,
        sim_realtime_factor: Optional[float] = None,
        sim_step_count: Optional[int] = None,
        home_gait=None,
        snapshot=None,
        leg_dof_indices=None,
        go2_controller_fault: str = '',
        go2_locomotion_stage: str = 'unknown',
    ) -> tuple[np.ndarray, np.ndarray]:
        from scipy.spatial.transform import Rotation

        from elesim_sim.simulation.genesis.utils import (
            quat_wxyz_to_xyzw,
            to_numpy_1d,
        )

        if snapshot is not None:
            position, quat_wxyz, linear, angular = snapshot.base_fields(go2_entity)
        else:
            base = go2_entity.get_link("base")
            fields = (base.get_pos(), base.get_quat(), base.get_vel(), base.get_ang())
            lengths = (3, 4, 3, 3)
            if all(getattr(field, "is_cuda", False) for field in fields):
                from torch import cat
                packed = cat([field.reshape(-1)[:n] for field, n in zip(fields, lengths)])
                position, quat_wxyz, linear, angular = np.split(to_numpy_1d(packed), [3, 7, 10])
            else:
                position, quat_wxyz, linear, angular = (to_numpy_1d(field)[:n] for field, n in zip(fields, lengths))
        quaternion = quat_wxyz_to_xyzw(quat_wxyz)
        rotation = Rotation.from_quat(quaternion)
        rpy = rotation.as_euler("xyz", degrees=False)
        # The inverse is the transpose of this orthogonal matrix. Copy its
        # rows contiguously to preserve the summation order of inv().apply().
        world_to_body = rotation.as_matrix().T.copy()
        vectors = np.asarray([linear, angular], dtype=float)
        if vectors.shape != (2, 3):
            # einsum would broadcast single-component measurements.
            raise ValueError("expected 3D linear and angular velocities")
        linear_body, angular_body = np.einsum("ij,kj->ki", world_to_body, vectors)
        payload: dict[str, Any] = {
            "go2_base_pos": self._vec3(position),
            "go2_base_rpy": self._vec3(rpy),
            "go2_base_lin_vel_body": self._vec3(linear_body),
            "go2_base_ang_vel": self._vec3(angular_body),
            "go2_base_timestamp_s": self._stamp[0] if self._stamp else time.time(),
            "go2_controller_fault": str(go2_controller_fault)[:512],
            "go2_locomotion_stage": go2_locomotion_stage,
        }
        if leg_dof_indices is not None:
            # Mounted planning needs the measured leg positions at the same
            # instant as the base. Camera and stand targets can be stale.
            indices = list(leg_dof_indices)
            legs = (snapshot.position[indices] if snapshot is not None else
                    to_numpy_1d(go2_entity.get_dofs_position(dofs_idx_local=indices)))
            values = np.asarray(legs, dtype=float).reshape(12)
            if not np.isfinite(values).all():
                raise ValueError("invalid measured Go2 leg positions")
            payload["go2_leg_q"] = values.tolist()
        if sim_time_s is not None:
            payload["go2_base_sim_time_s"] = float(sim_time_s)
        if home_gait is not None:
            payload['home_gait_status'] = dict(phase=home_gait.phase, outputs=home_gait.tick,
                segment=home_gait.entry_segment or '', reason=home_gait.reason)
        self._add_clock(
            payload,
            sim_time_s=sim_time_s,
            sim_wall_elapsed_s=sim_wall_elapsed_s,
            sim_realtime_factor=sim_realtime_factor,
            sim_step_count=sim_step_count,
        )
        self.publish(payload)
        return position.copy(), quat_wxyz.copy()

    def close(self) -> None:
        return None

    @staticmethod
    def _vec3(value: object) -> list[float]:
        array = np.asarray(value, dtype=float).reshape(3)
        return array.tolist()

    @staticmethod
    def _add_clock(
        payload: dict[str, Any],
        *,
        sim_time_s: Optional[float],
        sim_wall_elapsed_s: Optional[float],
        sim_realtime_factor: Optional[float],
        sim_step_count: Optional[int],
    ) -> None:
        if sim_time_s is not None:
            payload["sim_time_s"] = float(sim_time_s)
        if sim_wall_elapsed_s is not None:
            payload["sim_wall_elapsed_s"] = float(sim_wall_elapsed_s)
        if sim_realtime_factor is not None:
            payload["sim_realtime_factor"] = float(sim_realtime_factor)
        if sim_step_count is not None:
            payload["sim_step_count"] = int(sim_step_count)


__all__ = ["RuntimeTelemetry"]
