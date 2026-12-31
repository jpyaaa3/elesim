"""Headless UI actions for a dedicated Sim-only Pilot."""
import math
import time


def add_commands(sub):
    sub.add_parser("pilot", help="read Pilot's latest measured Sim feedback")
    arm = sub.add_parser("arm").add_subparsers(dest="operation", required=True)
    arm.add_parser("home")
    arm.add_parser("torque").add_argument("state", choices=("on", "off"))
    arm.add_parser("claw").add_argument("state", choices=("open", "close"))
    move = arm.add_parser("set", help="one UI slider in display units")
    move.add_argument("axis", choices=("linear", "roll", "s1", "s2"))
    move.add_argument("value", type=float)
    go2 = sub.add_parser("go2").add_subparsers(dest="operation", required=True)
    for pose in ("stand", "lie", "stop"):
        go2.add_parser(pose)
    walk = go2.add_parser("walk", help="bounded body velocity, then send zero")
    for axis in ("vx", "vy", "wz"):
        walk.add_argument("--" + axis, type=float, default=0.)
    walk.add_argument("--seconds", type=float, required=True)


class Pilot:
    def __init__(self, session, cfg):
        self.session = session
        self.cfg = cfg

    def feedback(self, boot):
        self.session.dispatch_callbacks()
        status = self.session.status
        if not status.pilot_online or status.last_snapshot_age_s > 1:
            raise RuntimeError(status.last_error or "no fresh Pilot snapshot")
        get = self.session.service_value
        target = get("active_endpoint")
        peers = [p for p in get("available_endpoints", []) if p["endpoint_id"] == target]
        if (target != self.cfg.sim_id or len(peers) != 1 or peers[0]["role"] != "sim"
                or peers[0].get("instance_id") != boot or not peers[0].get("control_selectable")):
            raise RuntimeError("Pilot is not controlling this exact Sim boot")
        host = get("current_host_state")
        if not host or not host.connected or not 0 <= host.rx_age_s <= 1:
            raise RuntimeError("no fresh Pilot target feedback")
        return dict(pilot=self.cfg.pilot_id, sample_s=host.sim_time_s, age_s=host.rx_age_s,
                    torque=host.torque_enabled, claw_closed=host.claw_closed,
                    q=vars(host.q) if host.q else None, u=vars(host.u) if host.u else None,
                    base_m=host.go2_base_pos, legs_rad=host.go2_leg_q,
                    velocity_body=host.go2_base_lin_vel_body, rpy=host.go2_base_rpy,
                    pose=host.go2_sport_pose, fault=host.safety_fault or host.go2_controller_fault)

    def call(self, boot, name, *args, **kwargs):
        result = []
        rid = self.session.submit("service_call", name, *args, **kwargs,
            expected_sim=[self.cfg.sim_id, boot], request_timeout_s=1.,
            on_result=lambda _: result.append(None), on_error=lambda e: result.append(str(e)))
        deadline = time.monotonic() + 1.5
        while not result:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"unknown Pilot result for {rid}, inspect feedback")
            self.session.dispatch_callbacks()
            time.sleep(.005)
        if result[0] is not None:
            raise RuntimeError(result[0])
        return rid

    def execute(self, action, boot, snapshot, operation=None, **params):
        before = self.feedback(boot)
        if action == "pilot":
            return {"feedback": before}
        stop = action == "go2" and operation == "stop"
        off = action == "arm" and operation == "torque" and params["state"] == "off"
        if not (stop or off) and (before["fault"] or snapshot().status.paused):
            raise RuntimeError(before["fault"] or "Sim paused")
        if action == "arm":
            if operation == "set":
                if not before["torque"] or params["axis"] not in ("linear", "roll", "s1", "s2"):
                    raise ValueError("requires torque and a valid arm axis")
                rid = self.call(boot, "apply_partial_control_u", {params["axis"]: params["value"]})
            elif operation == "torque" and params["state"] in ("on", "off"):
                rid = self.call(boot, "torque_" + params["state"])
            elif operation == "claw" and params["state"] in ("open", "close"):
                rid = self.call(boot, "send_claw_command", closed=params["state"] == "close")
            elif operation == "home":
                rid = self.call(boot, "home_controls")
            else:
                raise ValueError("unknown arm operation")
        elif operation in ("stand", "lie"):
            rid = self.call(boot, "send_go2_sport_pose",
                            pose="stand_up" if operation == "stand" else "stand_down")
        elif stop:
            rid = self.stop(boot)
        elif operation == "walk":
            return self.walk(boot, snapshot, **params)
        else:
            raise ValueError("unknown GO2 operation")
        return {"pilot_request": rid, "accepted": True, "before": before}

    def stop(self, boot):
        return self.call(boot, "send_go2_velocity", vx=0., vy=0., wz=0.)

    def walk(self, boot, snapshot, *, vx, vy, wz, seconds):
        if not .1 <= seconds <= 5 or not all(math.isfinite(v) and abs(v) <= limit
                for v, limit in zip((vx, vy, wz), (.45, .6, .8))):
            raise ValueError("walk bounds: 0.1..5 wall seconds, |vx,vy,wz| <= 0.45,0.6,0.8")
        epoch = snapshot().status.epoch
        end = time.monotonic() + seconds
        sent = 0
        try:
            while time.monotonic() < end:
                state = snapshot().status
                host = self.feedback(boot)
                if state.paused or state.epoch != epoch or host["fault"] or host["base_m"] is None:
                    raise RuntimeError("GO2 state unavailable or changed")
                self.call(boot, "send_go2_velocity", vx=vx, vy=vy, wz=wz)
                sent += 1
                time.sleep(min(.04, max(0, end-time.monotonic())))
        finally:
            stop = self.stop(boot)
        return {"velocity_acks": sent, "stop_request": stop}
