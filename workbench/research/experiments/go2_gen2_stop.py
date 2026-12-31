"""Offline stop arbitration at the receiver, never changes a motion lease."""
def bounded_stop(motion, *, lease_live, safety_stop, active, last, now_ns):
    velocity,request,sequence,segment,circle=motion
    if (lease_live and not safety_stop and active and last and last["lease_ok"]
            and last["body"].get("source")=="go2_teleop"
            and any(last["body"]["go2_vel"]) and last["effective"][2]==sequence
            and (last["effective"][3] or "").startswith("teleop-")
            and now_ns-last["t"]>=500_000_000 and not any(velocity)
            and request is None and segment is None and circle is None):
        return velocity,"brake",sequence,"teleop-brake",None
    return motion
