import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_deadline_budget_probe import minimum_slack


@pytest.mark.parametrize("load,mu,cap,expected", [(1.,.5,6.,0.), (.5,.5,6.,1.5),
                                                   (0.,.5,6.,3.), (1.,0.,20.,3.)])
def test_support_force_restrictions(load,mu,cap,expected):
    maps = np.zeros((6,3))
    maps[0,0] = 1.
    bias = np.array([4.,0,0,0,0,0])
    assert minimum_slack(maps,bias,np.ones(6),load,mu,cap) == pytest.approx(expected)


def test_two_individually_resolvable_bounds_can_conflict():
    maps = np.zeros((6,3))
    maps[[0,3],0] = 1.
    bias = np.array([4.,0,0,-4.,0,0])
    assert minimum_slack(maps,bias,np.ones(6),1.,.8,20.) == pytest.approx(3.)


def test_level_hover_and_falling_horizon():
    from workbench.research.analysis.go2_gen2_deadline_budget_horizon import simulate
    x = np.zeros(12)
    feet = np.tile([[.2,.1,-.3],[.2,-.1,-.3],[-.2,.1,-.3],[-.2,-.1,-.3]], (12,1,1))
    fields = (x,x,feet,np.ones((12,4)),np.ones((12,4)),20.,np.eye(3),np.eye(3),
              False,0.,np.zeros((4,3)),0.,0.,np.zeros(4),np.zeros((12,4,6,3)),
              np.zeros((12,4,6)),np.ones((12,4,6)))
    meta = dict(dt=.02,friction=.55,fz=180.)
    force = np.zeros_like(feet)
    result = simulate(fields,force,meta)
    assert result["terminal_z_mm"] == pytest.approx(-.5*9.81*.24**2*1000)
    force[:,:,2] = 20.*9.81/4.
    result = simulate(fields,force,meta)
    assert result["terminal_z_mm"] == pytest.approx(0.)
    assert result["cost"] == pytest.approx(0.)
    fields[-2][5,2,3] = 2.
    assert simulate(fields,force,meta)["cost"] is None
    force[0,1,0] = 100.
    with pytest.raises(ValueError, match="force bounds"):
        simulate(fields,force,meta)


def test_full_foot_hull_uses_world_centers_after_warmup():
    from workbench.research.analysis.go2_gen2_deadline_budget_horizon import placement
    poses = np.zeros((182, 14+14))
    poses[180:,20] = 1.
    poses[180:,24] = 1.
    poses[181,24] = 0.
    poses[181,27] = 1.
    rows = np.zeros((2,59))
    rows[:,44:56] = [.2,.1,0, .2,-.1,0, -.2,.1,0, -.2,-.1,0]
    z = dict(rows=rows, held_samples=poses, held_ticks=np.arange(-180,2),
             held_centers=np.array([[0,.1,0],[0,.2,0]]),g2_mass=np.array([1.,3.]))
    np.testing.assert_allclose(placement(z),[75.,25.],atol=1.e-8)
