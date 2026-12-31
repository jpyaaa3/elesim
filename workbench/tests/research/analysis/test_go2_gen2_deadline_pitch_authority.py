import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_pitch_authority as audit


@pytest.mark.parametrize("pitch", [-2., -.5, .5, 2.])
def test_held_pitch_and_live_pitch(monkeypatch, pitch):
    monkeypatch.setattr(audit.brake, "_basis", lambda _: np.ones(12))
    obs = np.zeros((3, 52))
    obs[0, 4] = .11 * pitch
    weights = np.zeros(len(audit.FEATURES))
    weights[audit.PITCH] = .25
    opts = np.zeros((1, 7 + len(weights)))
    opts[0, 7 + audit.PITCH] = np.clip(pitch, -1., 1.)
    opts[0, 2] = .25 * opts[0, 7 + audit.PITCH]
    values, clipped = audit.proposals(obs, opts, 0, weights, 2)
    assert clipped == (abs(pitch) > 1)
    np.testing.assert_allclose(values[:, 0], [np.tanh(opts[0, 2]), np.tanh(.25*pitch), 0., -1., 1.])
    opts[0, 7 + audit.PITCH] *= -1.
    with pytest.raises(ValueError, match="different pitch"):
        audit.proposals(obs, opts, 0, weights, 2)


def test_no_contact_authority(monkeypatch):
    monkeypatch.setattr(audit.brake, "_basis", lambda _: np.zeros(12))
    values, clipped = audit.proposals([None], [], -1, [], 0)
    assert not values.any() and not clipped
