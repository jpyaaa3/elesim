"""Host-side PyMPC limits must agree with the per-stage and per-foot definitions."""
import numpy as np
import pytest

from elesim_sim.robot.go2.pympc_solver import PyMpcForceSolver, support_load_horizon


@pytest.mark.parametrize("length", [1, 2, 12, 37])
def test_support_ramp_matches_sequential_updates(length):
    rng = np.random.default_rng(length)
    contacts = rng.integers(0, 2, (length, 4)).T
    loads = rng.random(4)
    for dt in (.001, .02, .11):
        expected = np.zeros((length, 4))
        expected[0] = contacts[:, 0] * loads
        for k in range(1, length):
            expected[k] = np.where(contacts[:, k], np.minimum(1., expected[k-1] + dt / .06), 0.)
        actual = support_load_horizon(contacts, loads, dt)
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("bad", [np.inf, np.nan, -.1, .5])
def test_invalid_future_contact_is_rejected(bad):
    contacts = np.ones((4, 12))
    contacts[2, -1] = bad
    with pytest.raises(ValueError, match="binary"):
        support_load_horizon(contacts, np.ones(4), .02)


def test_force_bounds_all_contact_masks_and_input_ownership():
    solver = PyMpcForceSolver(backend="jax_mppi", solver_factory=object)
    rng = np.random.default_rng(42)
    for mask in range(16):
        contacts = ((mask >> np.arange(4)) & 1)[:, None]
        raw = rng.normal(size=24)[::2] * 500.
        raw[2::3] = [-1., 0., 35., 300.]
        raw.flags.writeable = False
        expected = raw.copy().reshape(4, 3)
        for i, foot in enumerate(expected):
            if contacts[i, 0] == 0:
                foot[:] = 0.
            else:
                foot[2] = np.clip(foot[2], 0., solver.max_normal_force_n)
                limit = solver.friction * foot[2]
                foot[:2] = np.clip(foot[:2], -limit, limit)
        actual = solver._validate_force(raw, 0, contacts)
        assert not np.shares_memory(actual, raw)
        np.testing.assert_array_equal(actual, expected)
        assert actual.tobytes() == expected.tobytes()
    with pytest.raises(ValueError, match="finite"):
        solver._validate_force(np.full(12, np.nan), 0, np.zeros((4, 1)))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("friction", [.55, 0.])
def test_contact_clipping_preserves_bounds_and_zero_sign(dtype, friction):
    from elesim_sim.robot.go2.pympc_solver import clip_contact_forces

    cap = 180.
    for mask in range(16):
        contacts = ((mask >> np.arange(4)) & 1)[:, None]
        for last_normal in (1., -0., -3.):
            raw = np.array([[100., -101., 250.], [-0., 0., 1.],
                            [11., -11., 20.], [-2., 3., last_normal]], dtype=dtype)
            expected = raw.copy()
            for foot, active in zip(expected, contacts[:, 0]):
                if not active:
                    foot[:] = 0.
                    continue
                normal = float(np.clip(foot[2], 0., cap))
                foot[2] = normal
                foot[:2] = np.clip(foot[:2], -friction * normal, friction * normal)
            clip_contact_forces(raw, contacts[:, 0], friction, cap)
            assert raw.tobytes() == expected.tobytes()
