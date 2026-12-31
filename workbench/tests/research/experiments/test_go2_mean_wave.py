import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

research=Path(__file__).resolve().parents[3]/'research'
with patch.object(sys,'path',[str(research/'experiments'),str(research/'analysis'),*sys.path]):
    from go2_path28_wrench import middle_wave, terminal_pulse


def test_mean_adjustment_preserves_endpoint_angle_and_rate():
    phase=2*np.pi*np.arange(24)/24
    args=(.022,-.008,.016)
    offset,rate=middle_wave(phase,*args)
    np.testing.assert_allclose(offset.mean(),args[0],atol=1e-12)
    for boundary in (0,2*np.pi):
        np.testing.assert_allclose(middle_wave(boundary,*args),[0,0],atol=1e-12)
    eps=1e-6
    plus=middle_wave(phase+eps,*args)[0]
    minus=middle_wave(phase-eps,*args)[0]
    np.testing.assert_allclose(rate,(plus-minus)*np.pi/(.48*eps),atol=1e-9)

def test_terminal_pulse_changes_only_the_approach_to_the_boundary():
    phase=2*np.pi*np.arange(24)/24
    offset,rate=terminal_pulse(phase,.01)
    np.testing.assert_array_equal(offset[:13],0.)
    np.testing.assert_array_equal(rate[:13],0.)
    np.testing.assert_allclose(offset[[15, 21]], [.01, -.01], atol=1e-14)
    assert np.max(np.abs(rate[13:])) > 0
    np.testing.assert_allclose(offset.mean(),0.,atol=1e-14)
    np.testing.assert_allclose(terminal_pulse(2*np.pi,.01),[0,0],atol=1e-14)
