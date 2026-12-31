"""Measured release and first foothold choices for the loaded CTS study."""
import numpy as np

if __package__:
    from .go2_compound_finish import _ease
else:
    from go2_compound_finish import _ease


def initial_hind_load(brake, sample):
    """Support the sole lightly loaded hind foot during the torque handoff."""
    if brake.age == 1 and brake.attitude[1] > np.deg2rad(6.):
        rear = sample.loads[0, 2:]
        if rear.min() <= 5. < rear.max() < 20.:
            brake.bearing_hind = 2 + int(rear.argmax())
            brake.reserve = min(4., 20. - rear.max())
    hind = getattr(brake, "bearing_hind", None)
    if hind is None or brake.age >= 10 or brake.done or hind == brake.leg:
        return 0.
    return brake.reserve*_ease(brake.age/4.)*_ease((10-brake.age)/5.)


def bound_launch(brake, loads, ticks, lead=0):
    """Return whether confirmed loading cancelled a pending launch."""
    if (brake.departing is not None and brake.launch_pair is None
            and loads.min() > 5. and loads[2:].min() >= .10*loads.sum()):
        brake.launch_limit = min(brake.launch_limit, ticks)
        if not brake.launch_limit:
            brake.departing = None
            if lead:
                brake.brake_lead = lead
            return True
    return False


def keep_departure(brake, sample):
    """Keep the normal measured CTS launch if the leading stance is too short.

    LoadedFinish._begin allocates 80 ms of drift before recentering. A foot
    with less spare reach than that cannot be assumed to remain in front
    of neutral through the brake. Preserve the existing departure checks,
    original launch window and 24-tick handoff.
    """
    if brake.departing is None or brake.launch_pair is not None:
        return False
    loads = sample.loads[0]
    if not (loads.min() > 5. and loads[2:].min() >= .10*loads.sum()):
        return False
    yaw = sample.rpy[0, 2]
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    speed = sample.world_velocity[0, :2] @ axis
    front = brake.departing[0] ^ 1
    reach = (sample.feet[0, front, :2]-sample.pos[0, :2]) @ axis
    return bool(speed >= .50 and reach-brake.ref['feet'][front, 0] < .080*speed)


def limit_trunk_advance(brake, sample, *, measured=False):
    """Keep the capture footprint ahead without pulling the trunk over a short stance."""
    # The CTS ramp can start on time and still end with both forefeet
    # trailing. In the measured variant assess the actual catch in either case.
    if brake.age == 0 and brake.guarded and (measured or getattr(brake, "brake_lead", 0)):
        yaw = brake.attitude[2]
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        speed = sample.world_velocity[0, :2] @ axis
        loaded = sample.loads[0, :2] > 5.
        if speed > .10 and loaded.all():
            reach = (sample.feet[0, :2, :2]-brake.origin[:2]) @ axis
            # The original center already allows 80 ms of forward drift.
            # Debit only a larger deficit, never command a backward step.
            deficit = np.min(brake.ref["feet"][:2, 0]-reach) - .080*speed
            travel = (brake.center[:2]-brake.origin[:2]) @ axis
            amount = min(.030, travel, deficit)
            if amount > 0.:
                brake.trunk_reserve = amount*axis
    if hasattr(brake, "trunk_reserve") and len(brake.done) == 4:
        if not hasattr(brake, "trunk_return"):
            brake.trunk_return = brake.age
        if brake.age < brake.trunk_return+32:
            brake.hold = False
            brake.phase = "settle"


def reserved_stance(brake, tick, local):
    """Match the existing body interpolation and return only after four landings."""
    if not hasattr(brake, "trunk_reserve"):
        return local
    from scipy.spatial.transform import Rotation
    u = _ease(tick/32.)
    blend = u
    if hasattr(brake, "trunk_return"):
        blend *= 1.-_ease((tick-brake.trunk_return)/32.)
    if not blend:
        return local
    angles = brake.attitude + u*(brake.level-brake.attitude)
    return local + Rotation.from_euler("xyz", angles).inv().apply(np.r_[blend*brake.trunk_reserve, 0.])


def hold_damping(brake, sample, goal, reaction, order):
    """Continue the existing horizontal damper through the return to Stand."""
    if (goal is None or not brake.hold or brake.fault or not brake.guarded
            or not hasattr(brake, "trunk_return") or len(brake.done) != 4):
        return goal
    return damp_supported_hold(brake, sample, goal, reaction, order)


def damp_supported_hold(brake, sample, goal, reaction, order):
    """Apply velocity feedback during the first 320 ms of a four-foot hold."""
    if not hasattr(brake, "hold_begin"):
        brake.hold_begin = brake.age
    elapsed = brake.age - brake.hold_begin
    if elapsed >= 32 or sample.loads[0].min() <= 5.:
        return goal
    available = sample.loads[0]-5.
    velocity = sample.world_velocity[0, :2]
    speed = np.linalg.norm(velocity)
    if speed <= 1.e-8:
        return goal
    # Keep the settling servo's 105 N/(m/s) and 1/4 contact-force limit.
    # Only the damper carries over. The measured quiet-state test stays live.
    gain = min(105., .25*available.sum()/speed) * (1.-_ease((elapsed-24)/8.))
    force = np.zeros((4, 3))
    force[:, :2] = (available/available.sum())[:, None] * (gain*velocity)
    joints = sample.q[0, order].reshape(4, 3)
    delta = reaction(joints, sample.rot[0].apply(force))/brake.kp
    delta *= .005/np.maximum(.005, np.abs(delta).max(axis=1, keepdims=True))
    return goal + delta.ravel()


def account_for_drift(brake, sample):
    """Allow for outward travel during the last loaded stance shift."""
    shift = brake.final_shift
    if (shift is None or not brake.guarded or not hasattr(brake, "trunk_reserve")
            or shift.begin != brake.age or shift.return_age is not None
            or brake.phase != "transfer" or brake.leg is not None or len(brake.done) != 3):
        return
    # Only increase an already requested inward shift. The actual lift
    # still requires the original pressure, geometry and load checks.
    length = float(np.linalg.norm(shift.offset))
    if not 0. < length < .030:
        return
    normal = shift.offset/length
    outward = -(normal @ sample.world_velocity[0, :2])
    if outward <= 0.:
        return
    height = sample.pos[0, 2] - sample.feet[0, brake.done, 2].mean()
    if not np.isfinite(height) or not np.isfinite(outward) or height <= 0.:
        raise ValueError("invalid support motion")
    # Use one inverted-pendulum time constant within the existing 240 ms
    # ramp. Keep the same 30 mm travel and forefoot target limits.
    extra = outward*min(.24, np.sqrt(height/9.81))
    shift.offset = min(.030, length+extra)*normal


def first_placement(brake, sample, ticks, prefer_margin):
    """Change a safe first choice only before the swing clock starts."""
    leg = brake.leg
    if not brake.guarded or brake.done or leg is None or brake.step:
        return
    if prefer_margin and brake.short_swing and leg < 2:
        partner = 3-leg
        margin = brake._support(sample, leg)
        loads = sample.loads[0]
        if (0. <= margin < .016 and abs(loads[partner]-loads[leg]) <= 5.
                and brake._support(sample, partner) > 2.*max(.008, margin)):
            brake._redirect(sample, partner)
        return
    # RepairFinish shortens short_swing after this hook, invalidating the
    # horizontal duration calculated from the requested swing length.
    if (ticks is None or leg < 2 or brake.short_swing or brake.front_ticks != 10
            or brake.swing_ticks != 12 or not brake.front_capture):
        return
    yaw = brake.attitude[2]
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    reach = (sample.feet[0, :2, :2]-sample.pos[0, :2]) @ forward
    speed = forward @ sample.world_velocity[0, :2]
    span = np.linalg.norm(brake.targets[leg, :2]-brake.lift[:2])
    front = leg-2
    # Reserve the existing 120 ms of body motion on the planted side.
    # Horizontal travel takes 84 ms regardless of total vertical swing time.
    if (speed > .10 and reach[front] > brake.ref['feet'][front, 0]+.12*speed
            and reach[front ^ 1] < .5*brake.ref['feet'][front ^ 1, 0]
            and .068*1.05 < span <= .084*1.05):
        brake.catch_width = 8.4/ticks
        brake.swing_ticks = ticks
