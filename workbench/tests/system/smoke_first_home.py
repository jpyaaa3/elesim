"""Exercise a nontrivial first Home from the perception-ready arm pose.

Run with elesim-dev python3 -m workbench.tests.system.smoke_first_home
--sros2 --output workbench/evidence/generated/first-home-01
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import time

from .first_motion import ROOT, main, run_scenario


def _sim(output, settings):
    import numpy as np
    from elesim_protocol import perception_ready_sim_q
    from elesim_sim.simulation.arm_clearance import joint_row
    from elesim_sim.telemetry import RuntimeTelemetry
    from .hug_sim_scene import FirstMotionEndpoint, fixture, save, setup

    state, bundle, profile = setup()
    state.linear_velocity_enabled = bundle.sim_config.arm_control_mode in {"ideal", "position"}
    start = joint_row(perception_ready_sim_q(bundle.mapping_config))
    goal = np.array(json.loads((ROOT / "payload/data/policies/hug-d100/manifest.json").read_text())["home"])
    tolerance = np.array([.001, .015, .015, .015])
    endpoint = FirstMotionEndpoint(endpoint_id=settings.system_id + "-sim", state=state,
                                   streams={}, settings=settings)
    telemetry = RuntimeTelemetry(endpoint.publish_telemetry)
    endpoint.start()
    try:
        sim, _, _, dt, legs = fixture(bundle, profile, initial_q=start, cylinder=False)
        mover, robot = sim.mover, sim.go2_entity
        state.seed_estimate_q(mover.current_4dof_q())
        # Local initial conditions only. No Pilot command can prime a writer.
        state.apply_command(dict(command="torque_on"))
        initial = joint_row(mover.measured_4dof_q())
        assert np.any(abs(initial - goal) > tolerance)
        save(output / "ready.json", dict(initial=initial.tolist(), home=goal.tolist()))
        peak = np.zeros(4)
        lease = None
        stops = {}
        deadline = time.monotonic() + 240.
        while time.monotonic() < deadline and not (output / "stop").exists():
            tick = sim.sim_step_count
            measured = mover.measured_4dof_q()
            with telemetry.frame() as frame:
                frame.send_actual_tip(None, arm_q=measured, sim_time_s=tick * dt, sim_step_count=tick)
                base = frame.send_go2_base(robot, sim_time_s=tick * dt, leg_dof_indices=legs,
                                           snapshot=sim.go2.posture_feedback_snapshot(),
                                           go2_locomotion_stage=sim.go2.locomotion_stage,
                                           go2_controller_fault=sim.go2.fault_reason)
                state.arm_clearance.update_base(*base)
            if lease is None:
                lease = endpoint.active_lease or None
            elif endpoint.active_lease != lease:
                raise RuntimeError("Home lost its first motion lease")
            if state.timed_arm_active():
                state.advance_sim_time(sim.sim_time_s(dt), measured, dt)
            cmd = state.physics_arm_command()
            sim.apply_sim_q(cmd.q, linear_velocity_m_s=cmd.linear_velocity_m_s,
                            roll_velocity_rad_s=cmd.roll_velocity_rad_s, timed_velocity=cmd.timed_velocity,
                            measured=cmd.measured, automatic=cmd.automatic)
            sim.step()
            assert sim.go2.locomotion_stage == "stand" and not sim.go2.fault_reason
            state.manipulation_evaluation_due(object_present=False)
            timed = state.timed_arm_status()
            if timed.get("state") == "cancelled":
                # Pilot may freeze an acknowledged segment after the free base
                # shifts and recertify its suffix under the same motion lease.
                if timed.get("reason") != "operator_cancelled":
                    raise RuntimeError(timed)
                stops[timed["id"]] = timed["tick"]
            actual = joint_row(mover.measured_4dof_q())
            peak = np.maximum(peak, abs(actual - joint_row(cmd.q)))
            if timed.get("state") == "completed" and not (output / "sim.json").exists():
                first_id = next(iter(stops), timed["id"])
                assert endpoint.first_motion == dict(operation="start_home", id=first_id)
                assert timed["tick"] > 0 and lease
                assert np.all(peak <= tolerance), peak
                assert np.all(abs(actual - goal) <= tolerance), (actual, goal)
                save(output / "sim.json", dict(first_motion=endpoint.first_motion, timed_arm=timed,
                                               recertified_after=stops,
                                               measured=actual.tolist(), error=abs(actual - goal).tolist(),
                                               peak_error=peak.tolist()))
            if not state.timed_arm_active():
                time.sleep(dt)
    finally:
        endpoint.close()


def _ui(output, settings):
    from elesim_ui.operator import RemoteControlService, RemotePanelState
    from elesim_ui.operator_session import OperatorSession
    from elesim_ui.peer_runtime import UiPeerChannel, UiPeerHub

    system = settings.system_id
    with ExitStack() as stack:
        hub = UiPeerHub(endpoint_id=system + "-ui", settings=settings)
        stack.callback(hub.close)
        session = OperatorSession(ui_id=system + "-ui", pilot_id=system + "-pilot",
                                  peer=UiPeerChannel(hub, "operator"))
        stack.callback(session.close)
        state = RemotePanelState(session)
        service = RemoteControlService(session, state)
        request, replies, errors = None, [], []
        deadline = time.monotonic() + 200.
        while time.monotonic() < deadline:
            service.poll()
            if errors or state.ik_failed:
                raise RuntimeError(errors or state.ik_status_msg)
            host = service.current_host_state()
            if (session.status.pilot_online and session.status.last_snapshot_age_s <= .35
                    and service.active_endpoint == system + "-sim" and host and host.torque_enabled
                    and host.q is not None and host.go2_base_pos is not None):
                if request is None:
                    request = service.home_controls(on_result=replies.append, on_error=errors.append)
                    print("Home request", request, flush=True)
                elif replies and not state.ik_running and (output / "sim.json").exists():
                    result = json.loads((output / "sim.json").read_text())
                    done = "timed Home measured complete " + result["timed_arm"]["id"]
                    log = (output / "pilot.log").read_text()
                    if done in log:
                        assert "Home return stopped" not in log
                        assert log.count("service_call home_controls ok") == 1
                        assert "timed Home start " + result["first_motion"]["id"] in log
                        for ident in result["recertified_after"]:
                            assert f"Home cancel {ident}:" in log
                        assert len(replies) == 1
                        return
            time.sleep(.01)
        raise TimeoutError(f"Home did not complete: {request}, {session.status}, {state.ik_status_msg}")


def run(output, *, sros2=False):
    system, report = run_scenario(output, __spec__.name, "home", sros2=sros2)
    print(json.dumps(dict(system=system, **report), indent=2))


if __name__ == "__main__":
    main(__doc__, run, _sim, _ui)
