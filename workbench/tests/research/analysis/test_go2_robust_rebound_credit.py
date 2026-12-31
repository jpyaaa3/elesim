import numpy as np

from workbench.research.analysis.go2_robust_rebound_credit import prefix_id,detect


def test_prefix_never_uses_future_or_current_residual():
    raw={k:np.zeros((6,50)) for k in ('rows','robust_feedback','rl_clock',
                                       'robust_phase','rl_sensors','write','robust_targets')}
    baseline=prefix_id(raw,2)
    for value in raw.values():
        value[3:]=42.
    raw['write'][2]=1.
    raw['robust_targets'][2,14:26]=.01
    assert prefix_id(raw,2)==baseline
    raw['robust_targets'][2,26]=.002
    assert prefix_id(raw,2)!=baseline


def test_rebound_screen_uses_delivered_load_velocity_and_rate():
    obs=np.zeros(52)
    obs[9]=.071
    obs[12:16]=20.
    assert detect(obs)
    obs[8]=.025
    assert not detect(obs)
    obs[8]=0.
    obs[13]=5.
    assert not detect(obs)
    obs[13]=9.
    obs[9]=.12
    assert not detect(obs)
