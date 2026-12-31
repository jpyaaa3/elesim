"""Robot D100 #179 from Pilot's execution tick to a 1 Mbps Protocol 2.0 PTY."""
import argparse
import hashlib
import ipaddress
import json
import multiprocessing as mp
import os
import re
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from elesim_protocol import CAPABILITY_MOTION_ARM, EndpointDescriptor, PeerClient
from elesim_protocol.payloads import ARM_PATH_CAPABILITY, ARM_STREAM_CAPABILITY
from .smoke_arm_trajectory import ROOT, FixtureService, settings

DATA = ROOT / "payload/data"
NATIVE = ROOT / "payload/runtime/native/robot/native_arm"
clock = time.monotonic
HOME_TICKS = [2730, 2048, 3981, 3981]


def config():
    from elesim_robot.config import load_config
    return load_config(ROOT / "payload/config/robot/default.yaml")


def ticks(path, cfg):
    from elesim_robot.arm.dynamixel import _native_config
    c = _native_config(cfg.arm, cfg.mapping, cfg.safety)
    t = (path - np.array(c.q_min)) / (np.array(c.q_max) - np.array(c.q_min))
    t[:, 0] = 1 - t[:, 0]
    lo, hi = np.array(c.motor_min_deg), np.array(c.motor_max_deg)
    raw = np.rint((lo + t*(hi-lo))*4095/360).astype(int)
    if cfg.mapping.roll_u_min == -180.:
        raw[:, 1] = np.rint((lo[1] + t[:, 1]*(hi[1]-lo[1]))*4096/360).astype(int)
    return np.where(np.array(c.motor_direction) < 0, 4095-raw, raw)


def pair_settings(system, peer, folder):
    # Only test participants on the private Tailscale interface. No multicast
    # or host clock assumptions. The operational domains are left alone.
    from dataclasses import replace
    address = ipaddress.IPv4Address(peer)
    if address not in ipaddress.IPv4Network("100.64.0.0/10"):
        raise ValueError("expected the test peer's Tailscale IPv4 address")
    vendor = folder/"cyclonedds.xml"
    vendor.write_text(f"""<CycloneDDS><Domain id="179"><General>
<Transport>udp</Transport><AllowMulticast>false</AllowMulticast>
<Interfaces><NetworkInterface name="tailscale0"/></Interfaces></General>
<Discovery><ParticipantIndex>auto</ParticipantIndex><Peers>
<Peer Address="{address}"/></Peers></Discovery></Domain></CycloneDDS>""")
    return replace(settings(system), network_interface="tailscale0", static_peers=(str(address),),
                   discovery_mode="static", vendor_config=str(vendor))


def robot(system, folder, home, stop, peer_ip=None, library=None):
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
                           safety=cfg.safety, library_path=library or folder/"arm.so")
    peer = PeerClient(EndpointDescriptor("d100-robot", "robot", (CAPABILITY_MOTION_ARM, ARM_STREAM_CAPABILITY, ARM_PATH_CAPABILITY)),
                      settings=pair_settings(system, peer_ip, folder) if peer_ip else settings(system))
    received, last = [], 0.
    progress = []
    uploaded = 0
    cancellation = None
    bus.start()
    try:
        runtime.hw.open()
        deadline = clock() + 90
        print("ROBOT_READY", system, device, flush=True)
        while not stop.is_set():
            if peer_ip and clock() >= deadline:
                break
            peer.heartbeat()
            for m in peer.receive(timeout_ms=20):
                if m.message_type == "lease_granted":
                    runtime.grant_lease(m.payload["pilot_id"], m.lease_id)
                elif m.message_type == "lease_revoked":
                    consumed = runtime.hw.stream_consumed()
                    runtime.revoke_lease()
                    if peer_ip:
                        deadline = min(deadline, clock()+.6)
                    if cancellation is None and consumed >= 0:
                        cancellation = dict(consumed=consumed, received=uploaded, at=clock(),
                                            after=runtime.hw.stream_consumed())
                elif m.message_type == "motion_command":
                    rx = clock()
                    ok, reason = runtime.apply(m)
                    assert "q" not in m.payload, "unexpected single-target fallback"
                    if "arm_path" in m.payload:
                        item = m.payload["arm_path"]
                        uploaded += len(item.get("points", [])) if ok else 0
                        received.append([m.message_id, rx, clock(), item, ok, len(bus.goals)])
                    if not ok:
                        print("REJECT", reason, flush=True)
                    peer.send("ack", target_id=m.source_id, lease_id=m.lease_id,
                              payload=dict(reply_to=m.message_id, ok=ok, reason=reason))
            runtime.tick()
            if peer_ip and runtime.hw.stream_consumed() == 2001:
                deadline = min(deadline, clock()+3.)
            if clock() - last >= cfg.safety.telemetry_period_s:
                last = clock()
                state = runtime.state()
                if "arm_path" in state:
                    progress.append([clock(), state["arm_path"]])
                state.update(go2_pose_source="measured", go2=dict(
                    position=[0., 0., .32], rpy=[0.]*3, linear_velocity_body=[0.]*3,
                    angular_velocity=[0.]*3, timestamp=time.time(), leg_q=[0.]*12))
                publish_mirror_telemetry(peer, state)
                if runtime.pilot_id:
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
            received=received, progress=progress, goals=goals, scans=scans, cancellation=cancellation,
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
    if (folder/"acks.json").is_file():
        # The clocks have different origins. Compare intervals on each host
        # and measure round trips entirely on Pilot's monotonic clock.
        acks = json.loads((folder/"acks.json").read_text())
        start = np.array(acks["start"])
        assert not result["lost"] and len(sent) == len(start)
        rtt = (np.array([acks["ack"][s[0]] for s in sent])-start)*1000
        result["ack_rtt_ms"] = dict(mean=float(rtt.mean()), p95=float(np.percentile(rtt, 95)),
                                    max=float(rtt.max()), over10=int(sum(rtt > 10)))
        # The second sample's latency is at least the growth in spacing
        # between successive dispatches and receipts (up to clock-rate error).
        growth = np.diff([r[1] for r in received]) - np.diff(start)
        result["max_gap_growth_ms"] = float(growth.max()*1000)
        result["gap_growth_index"] = int(growth.argmax())+1
    print("METRICS", json.dumps(result), flush=True)
    (folder/"summary.json").write_text(json.dumps(dict(result, missing_indices=missing), indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cancel", action="store_true", help="cancel once 100 samples have been consumed")
    parser.add_argument("--pause-pilot-ms", type=int, default=0,
                        help="pause the test Pilot once during motion, after a keepalive (0..100 ms)")
    parser.add_argument("--report", type=Path, help="check the combined Pilot and Robot recordings")
    parser.add_argument("--role", choices=("local", "pilot", "robot"), default="local")
    parser.add_argument("--peer-ip")
    parser.add_argument("--system")
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    if not 0 <= args.pause_pilot_ms <= 100:
        parser.error("expected 0 to 100 ms")
    if args.report:
        records = json.loads((args.report/"acks.json").read_text())
        sent = json.loads((args.report/"pilot.json").read_text())
        check_run(args.report, sent, records["phase"], args.cancel)
        return
    if args.role == "local":
        system = "serial_" + uuid.uuid4().hex[:12]
    else:
        if not re.fullmatch(r"serial_[0-9a-f]{12}", args.system or "") or not args.peer_ip:
            parser.error("use an isolated serial_<12 hex digits> and --peer-ip on both hosts")
        system = args.system
    folder = ROOT/"workbench/evidence/generated"/system
    folder.mkdir(parents=True)
    if args.role == "robot":
        if not args.library or not args.library.is_file():
            parser.error("provide the test build with --library")
        robot(system, folder, HOME_TICKS, mp.Event(), args.peer_ip, args.library.resolve())
        return

    from elesim_pilot.arm_trajectory import ArmTrajectory
    from elesim_pilot.connection import PilotConnection
    from elesim_pilot.pick.client import ControlClient
    from elesim_pilot.pick.state import PanelState
    from elesim_pilot.robot.arm.curobo import load_planning_model
    from elesim_pilot.robot_hug import HugModel, RobotHug, bind_robot_d100, robot_d100_commands

    model = HugModel(DATA/"policies/hug-d100")
    bind_robot_d100(model)
    row = next(r for r in model.capture.rows if r["point"] == 179)
    path = robot_d100_commands(model, row)
    assert path.shape == (2001, 4) and model.meta["dt_s"] == .01
    cfg = config()
    expected = ticks(path, cfg)
    np.save(folder/"expected.npy", expected)
    print("RUN", folder, "path_sha256", hashlib.sha256(path.astype("<f8").tobytes()).hexdigest(),
          "servo_reference_sha256", row["servo_sha256"], flush=True)
    if args.role == "local":
        subprocess.run([sys.executable, str(NATIVE/"build.py"), str(folder/"arm.so")], check=True)
    else:
        assert expected[0].tolist() == HOME_TICKS
    link = ControlClient(cfg=cfg.mapping)
    connection = PilotConnection(pilot_id="d100-pilot", initial_target="d100-robot",
                                 mapping=cfg.mapping, state_sink=link, dds_settings=pair_settings(system, args.peer_ip, folder)
                                 if args.role == "pilot" else settings(system))
    link.attach_sender(connection.submit)
    service = FixtureService(link, connection)
    service._ik_context_for_host = lambda host: {"base_world_T": np.eye(4)}
    runner = ArmTrajectory(connection, service, PanelState(),
                           model_dir=DATA/"models/planning/zed-mini", world_path=ROOT/"payload/config/pilot/world.yaml")
    service.runner = runner
    _, bounds = load_planning_model(runner.model_dir)
    # Start at the post-planning boundary. Fixed base and cylinder, real capture validation.
    hug = SimpleNamespace(demo=False, model=model, point=179, diameter=100, bounds=bounds,
                          base=np.eye(4), target=np.array([.407, .102, .55]),
                          solver_xy=np.array(row["xy_mm"]), node_from_base=np.eye(3))
    hug.validate = lambda base, **kw: RobotHug.validate(hug, base, **kw)
    hug.validate(np.eye(4))
    runner._robot_hug = hug
    runner._plan_kind = "robot-hug"
    runner._plan = path, .01
    runner._hug_diameter_mm = 100
    sent, errors = [], []
    acknowledgments = {}
    pause = []
    dispatch, receive = connection.send_arm_path, connection.handle_envelope

    def timed_send(item, route):
        at = clock()
        if item["op"] == "chunk":
            offset = item["offset"]
            assert np.array_equal(item["points"], path[offset:offset+len(item["points"])])
        msg = dispatch(item, route)
        sent.append([msg.message_id, at, clock(), item])
        if (args.pause_pilot_ms and not pause and runner._index >= 400
                and item["op"] == "keepalive"):
            pause.append(clock())
            time.sleep(args.pause_pilot_ms / 1000)
            pause.append(clock())
        return msg

    def timed_receive(endpoint, message):
        if message.message_type == "ack":
            acknowledgments[message.payload["reply_to"]] = clock()
        return receive(endpoint, message)

    connection.send_arm_path = timed_send
    connection.handle_envelope = timed_receive
    requested = False

    def tick():
        nonlocal requested
        try:
            if not requested and connection.lease_id and connection.active_target:
                connection._active_endpoint.send("motion_command", target_id="d100-robot",
                    lease_id=connection.lease_id, payload={"command": "torque_on"})
                requested = True
            if runner._phase == "idle" and link.get_state().torque_enabled:
                runner._route = runner.route()
                runner._start = path[0].copy()
                runner._target = hug.target.copy()
                runner.state.set_target(*hug.target)
                runner._digest_at_plan = runner._digest()
                runner._prepared_at = clock()
                runner._phase, runner._plan_id = "ready", "d100-179"
                runner.execute_arm_trajectory("d100-179", 100)
                print("UPLOAD", runner._route[0], flush=True)
            runner.tick()
            if args.cancel and runner._phase == "executing" and runner._index >= 100:
                runner.cancel_arm_trajectory()
        except Exception as exc:
            errors.append(exc)

    connection.control_tick = tick
    connection.motion_guard = runner.allow_motion
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    child = ctx.Process(target=robot, args=(system, folder, expected[0], stop))
    if args.role == "local":
        child.start()
    try:
        connection.start()
        start = clock()
        while runner._phase not in ("completed", "failed", "cancelled"):
            if errors:
                raise errors[0]
            if (args.role == "local" and not child.is_alive()) or clock()-start > (15 if runner._phase == "idle" else 110):
                raise RuntimeError((runner._phase, runner._index, link.get_state()))
            time.sleep(.02)
        time.sleep(.5 if args.cancel else .25)
    finally:
        stop.set()
        if args.role == "local":
            child.join(5)
        connection.close()
        (folder/"pilot.json").write_text(json.dumps(sent))
        if args.role == "local":
            (folder/"arm.so").unlink()
        (folder/"acks.json").write_text(json.dumps(dict(
            ack=acknowledgments, phase=runner._phase, reason=str(runner._reason), pause=pause)))
    if args.role == "local":
        assert child.exitcode == 0
    print("RESULT", runner._phase, runner._reason, runner._index, len(sent), flush=True)
    if errors:
        raise errors[0]
    if args.role == "pilot":
        assert runner._phase == ("cancelled" if args.cancel else "completed")
        return
    check_run(folder, sent, runner._phase, args.cancel)


def check_preload(folder, sent, records, phase, cancel):
    rx = records["received"]
    assert all(item[4] for item in rx)
    assert [(r[0], r[3]) for r in rx] == [(s[0], s[3]) for s in sent]
    starts = [i for i, r in enumerate(rx) if r[3]["op"] == "start"]
    assert len(starts) == 1 and starts[0] > 0
    start = starts[0]
    n = 0
    for _, _, _, chunk, _, writes in rx[:start]:
        assert chunk["op"] == "chunk" and chunk["offset"] == n
        assert chunk["count"] == 2001 and chunk["period_us"] == 10000
        assert writes == 0
        n += len(chunk["points"])
    assert n == 2001
    key = rx[start][3]["id"]
    assert all(r[3]["id"] == key for r in rx)
    assert all(r[3]["op"] == "keepalive" for r in rx[start+1:])
    progress = records["progress"]
    assert any(t <= rx[start][1] and p == dict(id=key, state="ready", received=n, consumed=0)
               for t, p in progress)
    restored = records["final_profiles"]
    assert restored[:4] == [[10, 218], [10, 218], [6, 122], [6, 218]]
    step = [[a, 0] for a, _ in restored[:4]] + restored[4:]
    goals = records["goals"]
    assert goals and goals[0][0] >= rx[start][1]
    assert len(records["goal_profiles"]) == len(goals)
    result = dict(uploaded=n, chunks=start, keepalives=len(rx)-start-1,
                  upload_to_start_ms=round((sent[start][1]-sent[0][1])*1000, 3),
                  max_supervision_gap_ms=round(max(np.diff([r[1] for r in rx[start:]]))*1000, 3),
                  writes=len(goals), phase=phase)
    pause = json.loads((folder/"acks.json").read_text()).get("pause")
    if pause:
        # Match the two keepalives around the injected pause by message order.
        # Pilot and Robot monotonic timestamps have independent origins.
        i = next(i for i, message in enumerate(sent) if message[1] >= pause[1])
        assert sent[i-1][2] <= pause[0] and rx[i-1][3]["op"] == rx[i][3]["op"] == "keepalive"
        begin, end = rx[i-1][1], rx[i][1]
        result["pause"] = dict(pilot_ms=round((pause[1]-pause[0])*1000, 3),
                               robot_gap_ms=round((end-begin)*1000, 3),
                               writes=sum(begin <= t < end for t, _ in goals))
    if cancel:
        cancelled = records["cancellation"]
        assert phase == "cancelled" and cancelled and cancelled["after"] == -1
        assert 100 <= cancelled["consumed"] < n and cancelled["received"] == n
        assert records["scans"][-1] > cancelled["at"] + .2
        before = [q for t, q in goals if t <= cancelled["at"]]
        assert before and all(q == before[-1] for t, q in goals if t > cancelled["at"])
        assert all(p == step for p in records["goal_profiles"][:len(before)])
        result["cancelled"] = cancelled
        result["discarded"] = n - cancelled["consumed"]
    else:
        assert phase == "completed"
        assert all(p == step for p in records["goal_profiles"])
        assert any(p == dict(id=key, state="completed", received=n, consumed=n)
                   for t, p in progress)
        path = np.load(folder/"expected.npy")
        ref = np.flatnonzero(np.diff(path, axis=0).any(axis=1)) + 1
        assert np.array_equal([q for _, q in goals], path[ref])
        ms = np.diff([t for t, _ in goals])[np.diff(ref)==1]*1000
        result.update(ordered=True, consumed=n, adjacent_write_ms=dict(
            n=len(ms), mean=round(float(ms.mean()), 3), p95=round(float(np.percentile(ms,95)), 3),
            max=round(float(ms.max()), 3), over15=int(sum(ms>15))))
    print("PRELOAD", json.dumps(result), flush=True)
    (folder/"summary.json").write_text(json.dumps(result, indent=2))


def check_run(folder, sent, phase, cancel):
    records = json.loads((folder/"robot.json").read_text())
    if "progress" in records:
        check_preload(folder, sent, records, phase, cancel)
        return
    restored = records["final_profiles"]
    assert restored[:4] == [[10, 218], [10, 218], [6, 122], [6, 218]]
    step = [[a, 0] for a, _ in restored[:4]] + restored[4:]
    profiles = records["goal_profiles"]
    assert len(profiles) == len(records["goals"]) and profiles
    # A subsequent lease cleanup may repeat the measured hold after restoration.
    cutoff = records["cancellation"]["at"] if cancel else float("inf")
    moving = [p for p, (t, _) in zip(profiles, records["goals"]) if t <= cutoff]
    assert moving and all(p == step for p in moving)
    assert all(p == restored for p in profiles[len(moving):])
    if cancel:
        last = records["goals"][len(moving)-1][1]
        assert all(g == last for _, g in records["goals"][len(moving):])
    print("STEP_GOALS", len(moving), "RESTORED", restored)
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
    assert len(sent) == len(np.load(folder/"expected.npy")) == 2001 and not result["lost"]
    assert result["ordered"], "serial goals differ from the ordered tick path"
    print("CONTINUITY ALL_TARGETS_IN_ORDER")


if __name__ == "__main__":
    main()
