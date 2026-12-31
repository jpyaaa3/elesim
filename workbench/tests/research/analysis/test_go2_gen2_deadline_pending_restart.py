"""A request alone cannot establish whether CTS already owns the motor output."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_deadline_transfer_pairs import pending_restart


def pending():
    n, stop, start = 600, 174, 394
    out = dict(case=json.dumps(dict(n=n, gen2_restart="stand",
                                    switch=[[stop, [0, 0, 0]], [start, [.8, 0, .8]]])),
               gen2_dispatch=np.zeros((n, 6)), trace=np.zeros((n, 39)),
               robust_feedback=np.zeros((n, 52)), rows=np.zeros((n+1, 59)),
               write=np.ones((n, 19)), robust_targets=np.ones((n, 50)),
               robust_phase=np.full(n, "place_RR"))
    out["gen2_dispatch"][:, 0] = np.arange(n)
    out["gen2_dispatch"][stop:, 1] = np.arange(n-stop)
    out["robust_feedback"][start:, :3] = [.8, 0, .8]
    out["rows"][start:-1, 56:59] = [.8, 0, .8]
    return out


def test_pending_only_until_last_intervention():
    z = pending()
    z["gen2_dispatch"][420, 1:3] = [-1, 1]
    assert pending_restart(z, np.array([310, 396, 402, 419]), 600) == [396, 402, 419]
    with pytest.raises(ValueError):
        pending_restart(z, np.array([396, 420]), 600)


@pytest.mark.parametrize("field, col, value", [
    ("write", 0, 0), ("write", 1, 0), ("robust_targets", 1, 0),
    ("gen2_dispatch", 0, 0), ("gen2_dispatch", 1, -1), ("gen2_dispatch", 2, 1),
    ("gen2_dispatch", 3, .2), ("trace", 1, .1), ("rows", 56, .1),
    ("robust_feedback", 0, .1), ("robust_phase", None, "walk"), ("robust_phase", None, "decel"),
])
def test_pending_proof_rejects_divergence_including_gaps(field, col, value):
    z = pending()
    if col is None:
        z[field][398] = value
    else:
        z[field][398, col] = value
    with pytest.raises(ValueError):
        pending_restart(z, np.array([396, 402]), 600)


def test_no_credit_for_motion_or_unknown_pause():
    z = pending()
    z["gen2_dispatch"][396, 3] = z["trace"][396, 0] = .1
    with pytest.raises(ValueError, match="during motion"):
        pending_restart(z, np.array([396]), 600)
    del z["gen2_dispatch"]
    with pytest.raises(ValueError, match="during motion"):
        pending_restart(z, np.array([396]), 600)
