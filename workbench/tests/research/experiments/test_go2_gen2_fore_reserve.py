"""The 80 ms forefoot check preserves an existing launch, never creates one."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_gen2_landing_replay as replay
from workbench.research.analysis.go2_gen2_stand_trim import brake as replay_brake
from workbench.research.experiments.go2_gen2_loaded_gait import (
    prepare_forward_release, transfer_class,
)
from workbench.research.experiments.go2_gen2_loaded_release import keep_departure
from workbench.tests.research.experiments.test_go2_gen2_bound308 import BOUND
from workbench.tests.research.experiments.test_go2_gen2_flight_launch import clock
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


CTS = dict(gen2_bearing_hind=True)
PLANTED = dict(CTS, gen2_planted_ticks=0, gen2_brake_lead=1)
RESERVE = dict(PLANTED, gen2_fore_reserve=True)


def _release(fore=0, yaw=0., seconds=.079):
    s, old = setup_brake()
    s.pos[0, :2] = [-.37, 1.82]
    s.rpy[0] = [0., 0., yaw]
    s.rot = Rotation.from_euler("xyz", s.rpy).inv()
    sign = 1 - 2*fore
    s.omega[0, 2] = .8*sign
    # Lateral velocity must not inflate the available longitudinal distance.
    s.world_velocity[0] = s.rot[0].inv().apply([.8, .31*sign, 0.])
    s.loads[0] = [70., 70., 20., 40.] if not fore else [70., 70., 40., 20.]
    local = old.ref["feet"].copy()
    local[[fore, 3-fore], 0] -= .04
    local[fore ^ 1, 0] += .8*seconds
    local[(3-fore) ^ 1, 0] += .04
    s.feet[0] = s.pos[0] + s.rot[0].inv().apply(local)
    return s, old


def _prepare(s, old, options, tick=431):
    config = dict(BOUND, **replay.OPTIONS, **options)
    brake = transfer_class(config)(old.ref, old.stand, config["event_stop"])
    prepare_forward_release(brake, s, tick)
    return brake


@pytest.mark.parametrize("speed", [.50, .8, 1.])
def test_strict_eighty_ms_boundary(speed):
    # Set both projected origins to zero to check the exact floating-point cut.
    s, _ = _release()
    b = SimpleNamespace(ref=dict(feet=np.zeros((4, 3))), departing=[0, 3], launch_pair=None)
    s.pos[0, 0] = 0.
    s.world_velocity[0, 0] = speed
    threshold = .080*speed
    s.feet[0, 1, 0] = np.nextafter(threshold, 0.)
    assert keep_departure(b, s) is True
    s.feet[0, 1, 0] = threshold
    assert keep_departure(b, s) is False
    s.feet[0, 1, 0] = np.nextafter(threshold, np.inf)
    assert keep_departure(b, s) is False


def test_pending_pair_requires_forward_speed_and_all_loaded_contacts():
    s, old = _release(seconds=.03)
    b = SimpleNamespace(ref=old.ref, departing=[0, 3], launch_pair=None)
    s.world_velocity[0, 0] = .499
    assert not keep_departure(b, s)
    s.world_velocity[0, 0] = .50
    assert keep_departure(b, s)
    b.launch_pair = [0, 3]
    assert not keep_departure(b, s)
    b.launch_pair = None
    s.loads[0, 0] = 5.
    assert not keep_departure(b, s)
    assert b.departing == [0, 3]


@pytest.mark.parametrize("fore", [0, 1])
@pytest.mark.parametrize("yaw", [0., 1.3, -2.8])
@pytest.mark.parametrize("seconds", [.079, .081])
def test_rotated_mirror_preserves_only_the_short_stance_launch(fore, yaw, seconds):
    s, old = _release(fore, yaw, seconds)
    prior = _prepare(s, old, PLANTED)
    assert prior.planted_brake and prior.departing is None and prior.brake_lead == 1
    b = _prepare(s, old, RESERVE)
    data = replay.inputs({"case": json.dumps(BOUND)}, profile=RESERVE)
    command = np.array([.8, 0., s.omega[0, 2]])
    other = replay_brake(json.loads(data["case"]), old.ref, old.stand, command)
    prepare_forward_release(other, s, 431)
    assert type(b) is type(other) and type(b) is not type(prior)
    assert b.pending_rear_contact == other.pending_rear_contact == "pair"
    assert b.planted_brake is other.planted_brake is (seconds > .080)
    assert b.departing == other.departing == ([fore, 3-fore] if seconds < .080 else None)
    assert b.launch_pair is None and b.release_offset == 0
    if seconds < .080:
        assert b.launch_limit == 6 and not hasattr(b, "brake_lead")
    else:
        assert b.launch_limit == 0 and b.brake_lead == 1
        assert [b.ramp_factor(k) for k in range(26)] == [prior.ramp_factor(k) for k in range(26)]


@pytest.mark.parametrize("tick", [430, 431])
@pytest.mark.parametrize("timeout", [False, True])
def test_unload_confirmation_dispatch_alignment_and_handoff(tick, timeout):
    s, old = _release()
    b = _prepare(s, old, RESERVE, tick)
    baseline = _prepare(s, old, CTS, tick)
    offsets, ramp = [], []
    for age in range(26):
        # One unloaded tick, a reload, then two consecutive unloaded samples.
        if not timeout:
            s.loads[0, [0, 3]] = 5. if age == 1 or age >= 3 else 35.
        ramp.append(clock(b, s, age))
        assert ramp[-1] == clock(baseline, s, age)
        assert b.departing == baseline.departing
        offsets.append(b.release_offset)
    confirmed = 6 if timeout else 4
    assert offsets == [min(k, confirmed) for k in range(26)]
    assert ramp[:confirmed+1] == [1.]*(confirmed+1)
    origin = confirmed-1 if not timeout and tick % 2 else confirmed
    remaining = 24-origin
    assert ramp[confirmed+1] == pytest.approx(
        ((24-confirmed-1)/remaining)**(b.power*remaining/24.))
    assert ramp[23] > 0. and ramp[24:] == [0., 0.]


@pytest.mark.parametrize("gate", ["slow", "unloaded", "light_left", "light_right",
                                  "weak_diagonal", "wrong_span", "airborne"])
def test_never_overrides_original_load_flight_or_geometry_gate(gate):
    s, old = _release()
    if gate == "slow":
        s.world_velocity[0, 0] = .499
    elif gate == "unloaded":
        s.loads[0] = [5., 95., 50., 50.]
    elif gate == "light_left":
        s.loads[0] = [70., 70., 19., 41.]
    elif gate == "light_right":
        s.loads[0] = [70., 70., 41., 19.]
    elif gate == "weak_diagonal":
        s.loads[0] = [95., 35., 20., 50.]
    elif gate == "wrong_span":
        s.feet[0, 3, 0] += .10
    else:
        s.loads[0, [0, 3]] = 0.
        s.feet[0, 0, 0] -= .04
    original = _prepare(s, old, PLANTED)
    b = _prepare(s, old, RESERVE)
    assert not keep_departure(b, s) and not b.planted_brake and not hasattr(b, "brake_lead")
    assert b.departing == original.departing and b.launch_pair == original.launch_pair
    if gate == "airborne":
        assert b.launch_pair == [0, 3]
    if gate in ("weak_diagonal", "wrong_span"):
        assert b.departing is None
    for k in range(25):
        assert clock(b, s, k) == clock(original, s, k)


@pytest.mark.parametrize("change", [
    dict(gen2_fore_reserve=1), dict(gen2_fore_reserve=False), dict(gen2_planted_ticks=2),
    dict(gen2_brake_lead=2), dict(gen2_floor_reach=True), dict(gen2_hind_damping=True),
    dict(gen2_final_support=True), dict(gen2_catch_center=True),
    "gen2_bearing_hind", "gen2_brake_lead", "gen2_planted_ticks",
])
def test_only_the_registered_standalone_profile_is_valid(change):
    bad = RESERVE.copy()
    if isinstance(change, str):
        del bad[change]
    else:
        bad.update(change)
    with pytest.raises(ValueError):
        transfer_class(dict(BOUND, **replay.OPTIONS, **bad))
    with pytest.raises(ValueError):
        replay.inputs({"case": "{}"}, profile=bad)


def test_recorded_flag_never_enables_treatment_by_itself():
    with pytest.raises(ValueError, match="unrequested"):
        replay.inputs({"case": json.dumps(RESERVE)}, profile=PLANTED)
    with pytest.raises(ValueError, match="conflicting"):
        replay.inputs({"case": '{"gen2_fore_reserve": 1}'}, profile=RESERVE)
