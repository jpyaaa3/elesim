"""The analysis and PPO collector must rank the same post-action states."""
import numpy as np
import pytest

pytest.importorskip('torch')

from workbench.research.analysis.go2_compound_diagnostic import controls, reward, MOTION
from workbench.research.experiments.go2_compound_residual import Decision, episode_from_rows


def test_logged_reward_matches_training_and_fall_penalty():
    r = np.zeros((MOTION+221,59))
    r[:,0] = np.arange(len(r))
    r[:MOTION,56:59] = [0,-.35,.8]
    r[:,10:14] = 20.
    r[30,10:14] = 0.
    r[:,44] = .002*np.sin(r[:,0])
    r[:,4] = .5*np.sin(r[:,0])
    r[-100:,9] = 1.
    yaw = 2.8+.008*np.minimum(MOTION,r[:,0])
    a = (yaw[:-1]+yaw[1:])/2
    r[1:,1:3] = np.cumsum(np.column_stack((np.sin(a),-np.cos(a)))*.0035,axis=0)
    r[:,6] = (np.rad2deg(yaw)+180)%360-180
    original = r.copy()
    draw = Decision(np.zeros((1,86)),np.zeros((1,3)),np.zeros(1),np.zeros(1),
                    r[:1,56:59],np.zeros((1,3)),0,True)
    records = [draw]*(MOTION//2)
    for label,kind,rows,fault in controls(r):
        metrics = reward(rows,fault)
        simulated = episode_from_rows(records,rows,fault=fault)
        assert metrics['total']==pytest.approx(float(simulated.rewards.sum()),abs=2e-5)
        if kind=='physics':
            assert label=='recorded' and metrics['terminal']==10
            recorded = metrics['total']
        else:
            assert metrics['total']<recorded
        if fault:
            assert metrics['steps']==88 and metrics['terminal']==-184
    np.testing.assert_array_equal(r,original)
