"""Robot D100 #332 from Pilot's execution tick to a 1 Mbps Protocol 2.0 PTY."""
import argparse
from dataclasses import replace
import json
import multiprocessing as mp
import os
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from elesim_protocol import CAPABILITY_MOTION_ARM, EndpointDescriptor, PeerClient
from elesim_protocol.payloads import ARM_STREAM_CAPABILITY
from .smoke_arm_trajectory import ROOT, FixtureService, settings as base_settings

DATA = ROOT / "payload/data"
NATIVE = ROOT / "payload/runtime/native/robot/native_arm"
clock = time.monotonic



def settings(system):
    return replace(base_settings(system), network_interface="lo", discovery_mode="static", static_peers=("127.0.0.1",))


def config():
    from elesim_robot.config import load_config
    from elesim_robot.exhibition import demo_profile
    cfg = demo_profile(load_config(ROOT / "payload/config/robot/default.yaml"))
    return replace(cfg, arm=replace(cfg.arm, baudrate=1000000))


def ticks(path, cfg):
    from elesim_robot.arm.dynamixel import _native_config
    c = _native_config(cfg.arm, cfg.mapping, cfg.safety)
    t = (path - np.array(c.q_min)) / (np.array(c.q_max) - np.array(c.q_min))
    t[:, 0] = 1 - t[:, 0]
    lo, hi = np.array(c.motor_min_deg), np.array(c.motor_max_deg)
    raw = np.rint((lo + t*(hi-lo))*4095/360).astype(int)
    return np.where(np.array(c.motor_direction) < 0, 4095-raw, raw)


def robot(system, folder, home, stop):
    from elesim_protocol.exhibition import MEASURED_ARM
    from elesim_robot.exhibition import DemoAdmission
    gate = DemoAdmission()
    from elesim_robot.arm.dynamixel import NativeArm
    from elesim_robot.main import publish_mirror_telemetry
    from elesim_robot.runtime import RobotRuntime
    from workbench.tests.apps.robot.test_native_pty import Bus
    bus = Bus()
    for axis, tick in enumerate([*home, 3868], 1):
        struct.pack_into("<I", bus.reg[axis], 132, tick)
    cfg = config()
    device = os.ttyname(bus.slave)
    runtime = RobotRuntime(mapping=cfg.mapping, hardware_config=cfg.arm,
                           safety_config=cfg.safety, device=device)
    runtime.hw = NativeArm(device, hardware=cfg.arm, mapping=cfg.mapping,
                           safety=cfg.safety, library_path=folder/"arm.so")
    peer = PeerClient(EndpointDescriptor("d100-robot", "robot", (CAPABILITY_MOTION_ARM, ARM_STREAM_CAPABILITY, MEASURED_ARM)),
                      settings=settings(system))
    received, last = [], 0.
    cancellation = None
    bus.start()
    try:
        runtime.hw.open()
        print("ROBOT_READY", system, device, flush=True)
        while not stop.is_set():
            peer.heartbeat()
            for m in peer.receive(timeout_ms=20):
                if m.message_type == "lease_granted":
                    runtime.grant_lease(m.payload["pilot_id"], m.lease_id)
                elif m.message_type == "lease_revoked":
                    consumed = runtime.hw.stream_consumed()
                    runtime.revoke_lease()
                    if cancellation is None and consumed >= 0:
                        cancellation = dict(consumed=consumed, received=len(received), at=clock(),
                                            after=runtime.hw.stream_consumed())
                elif m.message_type == "motion_command":
                    rx, slot = clock(), len(bus.scans)
                    ok, reason = gate.apply(runtime, m)
                    if "q" in m.payload:
                        received.append([m.message_id, rx, clock(), m.payload["q"], ok, slot, len(bus.scans)])
                    if not ok:
                        print("REJECT", reason, flush=True)
                    peer.send("ack", target_id=m.source_id, lease_id=m.lease_id,
                              payload=dict(reply_to=m.message_id, ok=ok, reason=reason))
            runtime.tick()
            if clock() - last >= cfg.safety.telemetry_period_s:
                last = clock()
                state = runtime.state()
                state.update(go2_pose_source="measured", go2=dict(
                    position=[0., 0., .32], rpy=[0.]*3, linear_velocity_body=[0.]*3,
                    angular_velocity=[0.]*3, timestamp=time.time(), leg_q=[0.]*12))
                publish_mirror_telemetry(peer, state)
                if runtime.pilot_id:
                    gate.observe(runtime.active_lease, state)
                    peer.send("telemetry", target_id=runtime.pilot_id,
                              lease_id=runtime.active_lease, payload=state)
    finally:
        # The PTY and JSON writer share the GIL. Freeze the run before cleanup
        # and serialize only after the native sampler has stopped.
        packets, profiles = list(bus.goals), list(bus.goal_profiles)
        scans, final_profiles = list(bus.scans), bus.profiles()
        runtime.close()
        peer.close()
        bus.stop.set()
        bus.join(1)
        os.close(bus.master)
        os.close(bus.slave)
        goals = [[stamp, [struct.unpack_from("<I", data, i)[0] for i in (1, 6, 11, 16)]]
                 for stamp, data in packets]
        (folder/"robot.json").write_text(json.dumps(dict(
            received=received, goals=goals, scans=scans, cancellation=cancellation,
            goal_profiles=profiles, final_profiles=final_profiles)))
        if bus.error:
            raise bus.error


def summarize(folder):
    sent = json.loads((folder/"pilot.json").read_text())
    robot = json.loads((folder/"robot.json").read_text())
    received, goals = robot["received"], robot["goals"]
    path = np.load(folder/"expected.npy")
    ref = np.flatnonzero(np.diff(path, axis=0).any(axis=1)) + 1
    stream = {s[0]: s for s in sent}
    rx = {r[0] for r in received}
    start, end = sent[0][1], sent[-1][1]
    scans = [s for s in robot["scans"] if received[0][1] <= s <= received[-1][1]]
    applied = np.array([g for _, g in goals])
    unique = set(map(tuple, applied))
    missing = [int(i) for i in ref if tuple(path[i]) not in unique]
    late = [stream[r[0]][2]-1 for r, n in zip(received, received[1:])
            if r[6] == n[5] == n[6] and r[3] != n[3]]
    def timing(stamps):
        ms = np.diff(stamps)*1000
        return dict(mean=round(float(ms.mean()), 3), p95=round(float(np.percentile(ms, 95)), 3),
                    max=round(float(ms.max()), 3), over15=int(sum(ms>15)))
    assert all(r[3] == stream[r[0]][3] and r[4] for r in received)
    assert [r[0] for r in received] == [s[0] for s in sent if s[0] in rx]
    ordered = np.array_equal(applied, path[ref])
    # Separate scheduled holds (repeated ticks) from changes one sample apart.
    contiguous = np.diff(ref) == 1
    intervals = np.diff([stamp for stamp, _ in goals])*1000
    adjacent = intervals[contiguous] if ordered else np.array([])
    result = dict(ordered=ordered, seconds=round(end-start, 3), sent=len(sent), received=len(received),
                  waits=sum(s[-1] for s in sent), lost=[s[2]-1 for s in sent if s[0] not in rx],
                  pilot_ms=timing([s[1] for s in sent]), robot_ms=timing([r[1] for r in received]),
                  scan_ms=timing(scans), expected_changes=len(ref), writes=len(goals),
                  distinct_written=len(unique), missing_ticks=len(missing),
                  same_scan_updates=len(late), same_scan_missing=len(set(late).intersection(missing)),
                  max_step=np.abs(np.diff(applied, axis=0)).max(axis=0).tolist(),
                  expected_max_step=np.abs(np.diff(path, axis=0)).max(axis=0).tolist(),
                  final_tick_error=(applied[-1]-path[-1]).tolist())
    if len(adjacent):
        result["adjacent_write_ms"] = dict(n=len(adjacent), mean=round(float(adjacent.mean()), 3),
                                            p95=round(float(np.percentile(adjacent, 95)), 3),
                                            max=round(float(adjacent.max()), 3))
    print("SERIAL", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cancel", action="store_true")
    args = parser.parse_args()
    system = "serial_" + uuid.uuid4().hex[:12]
    folder = ROOT/"workbench/evidence/generated"/system
    folder.mkdir(parents=True)
    from elesim_pilot.demo_cycle import DemoTrajectory, upright_release, STILL_FROM
    from elesim_pilot.demo_control import DemoConnection
    from elesim_pilot.pick.client import ControlClient
    from elesim_pilot.pick.state import PanelState
    from elesim_pilot.robot.arm.curobo import load_planning_model
    from elesim_pilot.robot_hug import HugModel, RobotHug, bind_robot_d100, robot_d100_commands

    model = HugModel(DATA/"policies/hug-d100")
    bind_robot_d100(model)
    row = next(r for r in model.capture.rows if r["point"] == 332)
    forward = upright_release(robot_d100_commands(model, row), model.meta["max_step"])
    path = np.concatenate((forward, forward[::-1][-STILL_FROM:]))
    assert path.shape == (3470, 4) and model.meta["dt_s"] == .01
    cfg = config()
    expected = ticks(path, cfg)
    np.save(folder/"expected.npy", expected)
    print("RUN", folder, row["servo_sha256"], flush=True)
    subprocess.run([sys.executable, str(NATIVE/"build.py"), str(folder/"arm.so")], check=True)
    link = ControlClient(cfg=cfg.mapping)
    connection = DemoConnection(pilot_id="pilot-main", ui_id="ui", initial_target="d100-robot",
                                mapping=cfg.mapping, state_sink=link, dds_settings=settings(system))
    link.attach_sender(connection.submit)
    service = FixtureService(link, connection)
    service._ik_context_for_host = lambda host: {"base_world_T": np.eye(4)}
    runner = DemoTrajectory(connection, service, PanelState(),
                           model_dir=DATA/"models/planning/zed-mini", world_path=ROOT/"payload/config/pilot/world.yaml")
    service.runner = runner
    _, bounds = load_planning_model(runner.model_dir)
    # Start at the post-planning boundary. Fixed base and cylinder, real capture validation.
    hug = SimpleNamespace(demo=False, model=model, point=332, diameter=100, bounds=bounds,
                          base=np.eye(4), target=np.array([.407, .102, .55]),
                          solver_xy=np.array(row["xy_mm"]), node_from_base=np.eye(3))
    hug.validate = lambda base, **kw: RobotHug.validate(hug, base, **kw)
    hug.validate(np.eye(4))
    runner._robot_hug = hug
    runner._plan_kind = "robot-hug"
    runner._plan = path, .01
    runner._hug_diameter_mm = 100
    sent, errors, advanced = [], [], []
    original = connection._remember_send
    def remember(msg, q, source):
        stamp = clock()
        assert msg.payload["arm_stream"]["index"] == len(sent)
        if runner._index > len(advanced):
            assert runner._index == len(advanced)+1
            assert np.array_equal(q, path[len(advanced)])
            advanced.append(stamp)
        sent.append([msg.message_id, stamp, runner._index, q, runner._tracking["waiting"]])
        original(msg, q, source)

    connection._remember_send = remember
    requested = False

    def tick():
        nonlocal requested
        try:
            if not requested and connection.feedback_matches(connection.motion_route()):
                connection._active_endpoint.send("motion_command", target_id="d100-robot",
                    lease_id=connection.lease_id, payload=connection._motion_payload(dict(command="torque_on", resume=False)))
                requested = True
            if runner._phase == "idle" and link.get_state().torque_enabled:
                runner._route = runner.route()
                runner._start = path[0].copy()
                runner._target = hug.target.copy()
                runner.state.set_target(*hug.target)
                runner._digest_at_plan = runner._digest()
                runner._prepared_at = clock()
                runner._phase, runner._plan_id = "ready", "d100-332"
                runner.execute_arm_trajectory("d100-332", 100)
                print("STREAM", runner._route[0], flush=True)
            runner.tick()
            if args.cancel and runner._phase == "executing" and len(sent) == 100:
                runner.cancel_arm_trajectory()
        except Exception as exc:
            errors.append(exc)

    connection.control_tick = tick
    connection.motion_guard = runner.allow_motion
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    child = ctx.Process(target=robot, args=(system, folder, expected[0], stop))
    child.start()
    try:
        connection.start()
        start = clock()
        while runner._phase not in ("completed", "failed", "cancelled"):
            if errors:
                raise errors[0]
            if not child.is_alive() or clock()-start > (15 if runner._phase == "idle" else 110):
                raise RuntimeError((runner._phase, runner._index, link.get_state()))
            time.sleep(.02)
        time.sleep(.5 if args.cancel else .25)
    finally:
        stop.set()
        child.join(5)
        connection.close()
        (folder/"pilot.json").write_text(json.dumps(sent))
        (folder/"arm.so").unlink(missing_ok=True)
    assert child.exitcode == 0
    print("RESULT", runner._phase, runner._reason, runner._index, len(sent), flush=True)
    if errors:
        raise errors[0]
    if not args.cancel:
        assert len(advanced) == len(path)
        print("PATH_SECONDS", round(advanced[-1]-advanced[0], 4), flush=True)
    check_run(folder, sent, runner._phase, args.cancel)


def check_run(folder, sent, phase, cancel):
    records = json.loads((folder/"robot.json").read_text())
    assert records["goal_profiles"] and all(
        p == records["final_profiles"] for p in records["goal_profiles"])
    if cancel:
        assert phase == "cancelled" and len(sent) == 100
        cancelled = records["cancellation"]
        assert cancelled and cancelled["after"] == -1
        assert 0 < cancelled["consumed"] < cancelled["received"] <= 100
        assert records["scans"][-1] > cancelled["at"] + .2
        hold = [g for t, g in records["goals"] if t > cancelled["at"] + .02]
        assert all(g == records["goals"][-1][1] for g in hold)
        print("CANCEL", cancelled, "subsequent_writes", len(hold))
        return
    assert phase == "completed"
    result = summarize(folder)
    assert result["final_tick_error"] == [0]*4
    assert len(sent) == len(np.load(folder/"expected.npy")) == 3470 and not result["lost"]
    assert result["ordered"], "serial goals differ from the ordered tick path"
    print("CONTINUITY ALL_TARGETS_IN_ORDER")


if __name__ == "__main__":
    main()
