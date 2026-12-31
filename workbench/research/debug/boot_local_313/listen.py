"""Sample Sim clock deltas from a running Pilot's signed DDS view.

Inside Pilot, source /opt/ros/humble/setup.bash and /opt/elesim/ros/install/setup.bash
as the installed entrypoint does. Run python3 - SIM_ID PILOT_ID SECONDS < listen.py.
The observed physics rate includes pacing, rendering work and any pauses.
"""

import argparse
import json
import math
import os
import statistics
import time


def control_topic(node, namespace, endpoint_key):
    prefix = f"{namespace}/peers/{endpoint_key}/"
    topics = [
        name for name, types in node.get_topic_names_and_types()
        if name.startswith(prefix) and name.endswith("/control")
        and name[len(prefix):].count("/") == 1 and "elesim_interfaces/msg/PeerEnvelope" in types
    ]
    if len(topics) == 1:
        return topics[0]
    return None


def clock_values(payload):
    data = json.loads(payload)
    if not isinstance(data, dict):
        return None
    steps = data.get("sim_step_count")
    wall = data.get("sim_wall_elapsed_s")
    sim = data.get("sim_time_s")
    if type(steps) is not int or not 0 <= steps < 2**63:
        return None
    if any(type(x) not in (int, float) or not 0 <= x < 1e12 for x in (wall, sim)):
        return None
    return steps, wall, sim


def summary(rows):
    # Telemetry can cover multiple physics ticks. These are interval averages,
    # never individual step latencies or decoded video frame timings.
    n, wall, sim, received = (b - a for a, b in zip(rows[0], rows[-1]))
    if min(n, wall, sim, received) <= 0:
        return {"error": "no_sim_progress"}
    periods = sorted(
        1000 * (b[1] - a[1]) / (b[0] - a[0])
        for a, b in zip(rows, rows[1:]) if b[0] > a[0]
    )
    return {
        "sim_steps": n,
        "sim_wall_s": wall,
        "simulated_s": sim,
        "physics_hz": n / wall,
        "wall_ms_per_step": 1000 * wall / n,
        "sim_dt_ms": 1000 * sim / n,
        "realtime_factor": sim / wall,
        "interval_mean_ms_per_step": {
            "p50": statistics.median(periods),
            "p95": periods[math.ceil(len(periods) * .95) - 1],
            "max": periods[-1],
        },
        "receive_span_s": received,
        "received_clock_hz": (len(rows) - 1) / received,
    }


def listen(args):
    from elesim_protocol.dds_transport import DdsRuntimeSettings, peer_node_key, ros_name_component

    cfg = DdsRuntimeSettings.from_env(endpoint_id=args.pilot)
    expected = f"/elesim/{cfg.system_id}/pilot/{args.pilot.replace('-', '_')[:63]}"
    if args.dev_local:
        if (cfg.security_profile != "trusted-network" or cfg.network_interface != "lo"
                or cfg.system_id != "clock313" or cfg.domain_id != 74
                or os.environ.get("ROS_LOCALHOST_ONLY") != "1"):
            return {"error": "expected_isolated_development_domain"}
    elif (cfg.security_profile != "sros2" or cfg.enclave != expected
            or os.environ.get("ROS_SECURITY_ENCLAVE_OVERRIDE", expected) != expected
            or os.environ.get("ROS_SECURITY_STRATEGY") != "Enforce"
            or os.environ.get("ROS_SECURITY_ENABLE", "").lower() != "true"):
        return {"error": "expected_enforced_pilot_view"}
    ros_args = cfg.apply_environment()
    import rclpy
    from elesim_interfaces.msg import PeerEnvelope
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    rclpy.init(args=list(ros_args))
    node = None
    try:
        node = rclpy.create_node(f"clock_observer_{os.getpid()}", namespace=cfg.namespace,
                                 enable_rosout=False, start_parameter_services=False)
        started = time.monotonic()
        while time.monotonic() - started < args.timeout:
            pilot = control_topic(node, cfg.namespace, peer_node_key(args.pilot))
            sim = control_topic(node, cfg.namespace, peer_node_key(args.sim))
            if pilot and sim:
                break
            rclpy.spin_once(node, timeout_sec=.1)
        else:
            return {"error": "missing_or_ambiguous_peer_topic"}

        rows = []
        last_seq = -1
        invalid = 0
        reset = False

        def observe(msg):
            nonlocal last_seq, invalid, reset
            if (msg.version != PeerEnvelope.PROTOCOL_MAJOR or msg.type != "telemetry"
                    or msg.source_id != args.sim or msg.target_id != args.pilot):
                return
            if (not msg.source_boot_id or not msg.target_boot_id or msg.seq <= last_seq
                    or ros_name_component(msg.source_boot_id, fallback="boot") != sim.split("/")[-2]
                    or ros_name_component(msg.target_boot_id, fallback="boot") != pilot.split("/")[-2]):
                invalid += 1
                return
            last_seq = msg.seq
            now = time.monotonic()
            try:
                sample = clock_values(msg.payload_json)
            except (ValueError, RecursionError):
                sample = None
            if sample is None:
                invalid += 1
                return
            if rows and any(x < y for x, y in zip(sample, rows[-1])):
                reset = True
                return
            rows.append((*sample, now))

        # A best-effort reader cannot hold up the reliable control writer.
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=64,
                         reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        node.create_subscription(PeerEnvelope, pilot, observe, qos)
        while not reset:
            deadline = rows[0][-1] + args.seconds if rows else started + args.timeout
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            rclpy.spin_once(node, timeout_sec=min(.2, remaining))
        result = {"samples": len(rows), "rejected": invalid, "requested_s": args.seconds}
        if reset:
            return dict(result, error="sim_clock_reset")
        if len(rows) < 2:
            return dict(result, error="insufficient_clock_samples")
        result["first_clock_wait_s"] = rows[0][-1] - started
        result.update(summary(rows))
        return result
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim")
    parser.add_argument("pilot")
    parser.add_argument("seconds", type=float)
    parser.add_argument("--dev-local", action="store_true")
    parser.add_argument("--timeout", type=float, default=15, help="seconds to first telemetry")
    args = parser.parse_args()
    if not (0 < args.seconds <= 600 and 0 < args.timeout <= 600):
        parser.error("duration and timeout must each be positive and at most 600 seconds")
    try:
        result = listen(args)
    except Exception as exc:
        # Runtime errors may contain configuration paths or wire data.
        result = {"error": type(exc).__name__}
    print(json.dumps(result, allow_nan=False), flush=True)
    raise SystemExit(int("error" in result))
