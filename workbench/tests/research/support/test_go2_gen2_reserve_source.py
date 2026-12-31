"""Static public-template checks and an executable, synthetic 100 Hz loop."""
import ast
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_brake_reserve as brake
from workbench.research.support import go2_gen2_reserve_source as source


_TEMPLATES = {
    "toe259f": ("v2-gap257", "0b17b090eed5755105fdb1ca1783ecc0b24fc46ff540ce10ab287c9ff231a672"),
    "level259f": ("v2-support260", "43505206e591225bd35b9cd6e47255029c809a1da293e86b691f585ae32eff86"),
}


@pytest.mark.parametrize("tag", _TEMPLATES)
def test_real_trial_has_one_change_before_prediction(tag):
    # Only read and parse the two frozen sources. Never execute a kit.
    name, pin = _TEMPLATES[tag]
    template = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1"/name/"trial.py"
    if not template.exists():
        pytest.skip("local public source snapshot not installed")
    raw = template.read_bytes()
    code = source.trial(raw, tag)
    ast.parse(code)
    assert sha256(code).hexdigest() == pin
    assert code.count(source._RESERVE) == 1 and code.replace(source._RESERVE, b"") == raw
    branch = [b"if event_stop:", b"if last[0]>0:", b"finish=forward_stop",
              b"finish.prepare_release(sensed)", b"age=-1 if release is None else k-release",
              b"finish.observe_release(age,sensed)", b"actual=last*finish.ramp_factor(age)",
              b"actual = reserve.command(age, sensed, actual)", b"if not k%2 and entry is None",
              b"predict(gait,projected if lead and lead.actor else sensed,actual[None],reflected)",
              b"landing = finish.command(sensed,tau) if finish and age>=24 else None"]
    cursor = code.index(b"def run(resources, gait, audit, case, out):")
    for step in branch:
        cursor = code.index(step, cursor) + len(step)
    assert (b"bias = pitch_target(sensed,last)" in code) == tag.startswith("level")
    other = next(t for t in _TEMPLATES if t != tag)
    for invalid, label in ((raw, other), (raw+b" ", tag), (code, tag), (raw, tag[:-1]+"s")):
        with pytest.raises(ValueError):
            source.trial(invalid, label)


_SYNTHETIC = b"""def walk(gait, path, finish, sensed, turns, parity):
    samples, dispatched = [], []
    restart_mode = False
    for last in turns:
        for age in range(-1, 28):
            k = age + parity
            actual = last
            if age>=0 and hasattr(finish,'ramp_factor'):
                if getattr(finish,'departing',None) is not None:
                    finish.observe_release(age,sensed)
                actual=last*finish.ramp_factor(age)
            if restart_mode:
                raise AssertionError()
            if not k%2:
                dispatched.append(actual)
            samples.append(actual)
    return samples, dispatched
"""


@pytest.fixture
def walk(monkeypatch):
    # Only our self-contained test loop is executed. Track calls to the real
    # filter, including the odd ticks on which CTS never consumes a command.
    events = []
    feet = np.array([[.19, .18, -.28], [.19, -.18, -.28],
                     [-.27, .18, -.28], [-.27, -.18, -.28]])
    sensed = SimpleNamespace(rpy=np.array([[0., .16, 0.]]), omega=np.zeros((1, 3)),
                             pos=np.zeros((1, 3)), world_velocity=np.array([[.8, 0., 0.]]),
                             loads=np.array([[100., 100., 0., 0.]]), feet=.6*feet[None])

    class Reserve(brake.BrakeReserve):
        def __init__(self, stand):
            assert stand is feet
            super().__init__(stand)
            events.append([])

        def command(self, age, sample, nominal):
            assert sample is sensed
            events[-1].append(age)
            return super().command(age, sample, nominal)

    class Finish:
        departing = 1

        def observe_release(self, age, sample):
            assert sample is sensed
            self.age = age

        def ramp_factor(self, age):
            assert age == self.age
            return max(0., 1.-age/24.)

    monkeypatch.setitem(sys.modules, "go2_gen2_brake_reserve", SimpleNamespace(BrakeReserve=Reserve))
    monkeypatch.setitem(source.SOURCES, "toe259f", sha256(_SYNTHETIC).hexdigest())
    scope = {}
    exec(source.trial(_SYNTHETIC, "toe259f"), scope)

    def run(path, turns, parity=0):
        gait = SimpleNamespace(ref={"feet": feet})
        values = scope["walk"](gait, path, Finish(), sensed, turns, parity)
        return tuple(np.array(x) for x in values)

    return run, events


@pytest.mark.parametrize("parity", [0, 1])
def test_forward_turn_runs_each_physical_tick_and_resets_per_stop(walk, parity):
    run, events = walk
    commands = np.array([[.81, 0., .8], [.82, 0., -.8]])
    original = commands.copy()
    reference, _ = run("D0", commands)
    assert not events
    samples, dispatched = run("D2", commands, parity)
    assert events == [list(range(24)), list(range(24))]
    np.testing.assert_array_equal(commands, original)
    np.testing.assert_array_equal(samples[:, 1:], reference[:, 1:])
    ages = np.tile(np.arange(-1, 28), 2)
    unchanged = (ages <= 0) | (ages >= 22)
    np.testing.assert_array_equal(samples[unchanged], reference[unchanged])
    assert np.all(samples[~unchanged, 0] > reference[~unchanged, 0])
    np.testing.assert_array_equal(dispatched, samples[(ages+parity) % 2 == 0])


def test_nonturns_reverse_and_lateral_never_construct_a_filter(walk):
    run, events = walk
    commands = np.array([[.8, 0., 0.], [-.8, 0., -.8], [0., 0., -.8],
                         [.8, .01, .8], [0., -.35, .8], [0., 0., 0.]])
    actual, _ = run("D2", commands)
    reference, _ = run("D0", commands)
    assert not events
    np.testing.assert_array_equal(actual, reference)


def test_unsigned_or_incompatible_trial_is_rejected():
    for candidate in (_SYNTHETIC, None, _SYNTHETIC.decode()):
        with pytest.raises(ValueError):
            source.trial(candidate, "toe259f")
    for tag in ("reach259f", "level259s", "", None):
        with pytest.raises(ValueError):
            source.trial(_SYNTHETIC, tag)
