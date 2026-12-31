"""A diagnostic restart does not transmit the first stop's hypothetical action."""
from pathlib import Path
import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_deadline_stop_opportunity import eligible


@pytest.mark.parametrize("study", ("swing-plus","swing-minus"))
@pytest.mark.parametrize("first_eligible", (False,True))
def test_two_stops(monkeypatch,study,first_eligible):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    stand = [.1,-.1,.1,-.1,.8,.8,1.,1.,-1.5,-1.5,-1.5,-1.5]
    targets = np.zeros((72,50))
    feedback = np.zeros((72,52))
    phases = np.full(72,"decel",dtype="U12")
    targets[:,26:38] = stand
    feedback[:,16:28] = stand
    feedback[:,12:16] = [35.,35.,40.,40.]
    for start,leg in ((6,0),(42,1)):
        phases[start-6:start] = "walk"
        feedback[start-6:start,:3] = [.8,0.,.8 if leg==0 else -.8]
        if first_eligible or leg:
            feedback[start-1:start+3,12+leg] = 0.
            feedback[start:start+3,24+leg] += .06
    seq = targets,feedback,phases
    assert eligible(*seq,6,72,study) == (dict(tick=6,leg=0) if first_eligible else None)
    assert eligible(*seq,42,72,study) == dict(tick=42,leg=1)
    assert eligible(*seq,42,42,study) is None
    np.testing.assert_array_equal(targets[:,14:26],0.)
