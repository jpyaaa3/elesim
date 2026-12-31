from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments import go2_robust_reverse_reference as reverse


def fixture(tmp_path):
    zeros = np.zeros((1, 12))
    sample = SimpleNamespace(q=zeros, dq=zeros, loads=np.array([[50., 0., 0., 50.]]))
    gait = SimpleNamespace(ref=dict(kp=np.full(12, 20.), kd=np.full(12, .5)),
                           policy=SimpleNamespace(bounds=np.array([[-1.]*12, [1.]*12])))
    keys = np.ones((5, 28))
    keys[3] = reverse.signature(zeros[0], zeros[0], sample.loads[0])
    path = tmp_path/reverse.FILE
    goals = np.ones((5, reverse.LENGTH, 12))*.01
    goals[:, 1::2] *= -1.
    np.savez(path, keys=keys, goals=goals)
    spec = dict(mode="reverse_reference", gain=1, sha256=sha256(path.read_bytes()).hexdigest())
    return sample, gait, spec


@pytest.mark.parametrize("sign", [-1, 0, 1])
def test_reference_keeps_native_landing_and_torque_limits(tmp_path, sign):
    sample, gait, spec = fixture(tmp_path)
    policy = reverse.ReverseReference(dict(spec, gain=sign), sample, tmp_path)
    assert policy.index == 3
    source = np.zeros(12)
    source[1] = 23.5
    for age in range(220):
        position = age >= reverse.LENGTH
        target = np.zeros(12) if position else source
        output = policy.command(age, sample, gait, target, position)
        if age < reverse.LENGTH-1 and sign:
            assert np.sign(output[0]) == sign
            assert output[1] == source[1]
        else:
            assert output is target
    axis = policy.export()["r_back_axis"]
    assert abs(axis[:, 6]).max() <= .04
    assert abs(axis[2:, 6]-axis[:-2, 6]).max() <= .01


def test_unknown_and_changed_reference(tmp_path):
    sample, gait, spec = fixture(tmp_path)
    sample.q += 3.
    policy = reverse.ReverseReference(spec, sample, tmp_path)
    assert policy.scale == 0.
    with pytest.raises(ValueError, match="schedule"):
        policy.command(0, sample, gait, np.zeros(12), True)
    with pytest.raises(ValueError, match="probe"):
        reverse.ReverseReference(dict(spec, seed=0), sample, tmp_path)
    with pytest.raises(ValueError, match="digest"):
        reverse.ReverseReference(dict(spec, sha256="0"*64), sample, tmp_path)
