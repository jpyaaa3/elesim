"""Check only the reward handoff. Force verification has a separate substep suite."""
import json
from unittest.mock import patch

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_impact_reward as audit


def pair():
    event = dict(start=210, region="body", link="base", point_local_m=[0., .1, 0.],
                 requested_ticks=12, impulse_ns=.5, direction_world=[0., 1., 0.],
                 outward_local=[0., 1., 0.])
    c = dict(n=420, key="WQ", tail=300, path="D2", split="A", robust=dict(mode="gen2", sha256="parent"),
             gen2_impacts=dict(stage=4, events=[event], trace_substeps=True))
    r = np.zeros((721, 59))
    r[:, 0] = np.arange(721)
    r[:420, 56:59] = [.8, 0., .8]
    r[:, 10:14] = 40.
    r[0, 9] = r[560:, 9] = 1.
    t = np.zeros((720, 50))
    t[:, 0] = np.arange(720)
    w = np.zeros((720, 19))
    w[:, 0] = 1.
    z = dict(case=json.dumps(c), fault="", rl_checkpoint="parent", write=w, robust_targets=t,
             robust_phase=np.full(720, "walk"), rows=r, motor=np.empty(0), knee_z=np.full((721,4), .2))
    return z, dict(z, robust_targets=t.copy())


def test_reward_requires_force_verification():
    trace, plain = pair()
    with pytest.raises(ValueError, match="unhooked"):
        audit.measured_reward(trace, plain)
    report = dict(start=210, recovery_end=272, observed_recovery=True, complete_impulse=True)
    with patch.object(audit, "verify_pair", return_value=[report]):
        info = audit.measured_reward(trace, plain)
        assert [x["tick"] for x in info["payments"]] == [209, 321, 349]
        assert not info["promote"] and not info["training"]
        report["observed_recovery"] = False
        with pytest.raises(ValueError, match="recovery"):
            audit.measured_reward(trace, plain)
        report["observed_recovery"] = True
        plain["robust_targets"][211, 1] = .01
        with pytest.raises(ValueError, match="robust_targets"):
            audit.measured_reward(trace, plain)
