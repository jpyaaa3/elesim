"""Delivered samples and stored commands must remain independently auditable."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from workbench.research.analysis.go2_lateral_revoke import replay, sample
from workbench.research.experiments.go2_compound_finish import LoadedFinish


def test_trace_decoding_preserves_delivery_timing_and_layout():
    row = np.arange(52.) / 100.
    delivered = sample(row)
    np.testing.assert_array_equal(delivered.loads[0], row[6:10])
    np.testing.assert_array_equal(delivered.omega[0], row[13:16])
    np.testing.assert_array_equal(delivered.q[0], row[16:28])
    np.testing.assert_array_equal(delivered.dq[0], row[28:40])
    np.testing.assert_array_equal(delivered.feet.ravel(), row[40:])
    np.testing.assert_allclose(delivered.rot.inv().as_euler("xyz")[0], row[3:6])
    with pytest.raises(ValueError):
        sample(row[:-1])


def test_replay_requires_a_matching_position_writer(tmp_path):
    root = Path(__file__).resolve().parents[4]
    home = root / "payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait"
    with np.load(home/"loaded_stand.npz") as z:
        ref = dict(z)
    stand = STAND_Q[LEG_ORDER]
    feet = Rotation.from_euler("xyz", ref["rpy"]).apply(ref["feet"])+ref["body"]
    row = np.r_[ref["body"], ref["rpy"], [50.]*4, np.zeros(6),
                ref["joints"], np.zeros(12), feet.ravel()]
    rows = np.tile(row, (222, 1))
    writes = np.zeros((221, 19))
    brake = LoadedFinish(ref, stand)
    for i in range(25, len(writes)):
        writes[i, 1] = 1.
        writes[i, 7:] = brake.command(sample(row), np.zeros(12))
    archive = dict(case=json.dumps({"n": 1}), stand=stand, domain_sensed=rows,
                   trace=np.zeros((221, 39)), write=writes)
    file = tmp_path/"test.npz"
    np.savez(file, **archive)
    peaks, active, _ = replay(file, ref)
    assert not peaks.any() and not active
    writes[-1, 7] += .001
    np.savez(file, **archive)
    with pytest.raises(ValueError, match="reconstruction"):
        replay(file, ref)
