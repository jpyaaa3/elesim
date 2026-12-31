"""Raw contact storage may have holes and stale padding after pruning."""
import numpy as np
import pytest

from workbench.tests.system.slam_step_terrain import TerrainRead, _ordered


def test_trim_and_permute_only_live_contacts():
    fields = {"geom_a": np.arange(5), "force": np.arange(15).reshape(5, 3)}
    order = np.array([4, 2, -1, 900, -1])
    raw = _ordered(fields, 2, order)
    assert raw["geom_a"].tolist() == [4, 2]
    assert raw["force"].tolist() == [[12, 13, 14], [6, 7, 8]]
    assert _ordered(fields, 0, order)["force"].shape == (0, 3)
    assert _ordered(fields, 2, None)["geom_a"].tolist() == [0, 1]


@pytest.mark.parametrize("count,order", [
    (-1, None), (6, None), (2, [0]), (1, [-1]), (1, [5]), (1, [1.0]), (1, [[1]])])
def test_invalid_contact_count_or_index_is_rejected(count, order):
    with pytest.raises(ValueError):
        _ordered({"geom_a": np.arange(5)}, count, None if order is None else np.array(order))


@pytest.mark.parametrize("field", ["position", "force", "quat", "base", "links"])
def test_verify_checks_all_vectors_even_for_signed_zero(field):
    def sample(modified):
        def array(name):
            return np.array([-0.0 if modified and name == field else 0.0])
        raw = {key: array(key) for key in ("geom_a", "geom_b", "link_a", "link_b", "position", "force")}
        return raw, array("base"), array("links"), array("quat")

    probe = TerrainRead.__new__(TerrainRead)
    probe.verify = True
    probe.steps = 0
    probe._read = lambda: sample(False)
    probe._public = lambda: sample(False)
    probe.read({})
    probe._public = lambda: sample(True)
    with pytest.raises(AssertionError, match="witness mismatch"):
        probe.read({})


def test_terrain_link_views_follow_writes_and_reject_rebinding():
    from types import SimpleNamespace as NS

    probe = TerrainRead.__new__(TerrainRead)
    probe.count_source = object()
    probe.state = NS(n_contacts=probe.count_source)
    probe.collider = NS(collider_state=probe.state)
    probe.robot = NS(_solver=NS(collider=probe.collider))
    probe.sorted = False
    probe.sources = {}
    probe.fields = {"geom_a": np.empty(0)}
    probe.count, probe.order, probe.base = np.array(0), None, 1
    probe.links = NS(_pos=np.zeros((2, 3)), _quat=np.zeros((2, 4)),
                     matches=lambda entity: entity is probe.robot)
    for i in [0., 2.]:
        probe.links._pos[1] = i
        probe.links._quat[1, 0] = -i
        _, base, positions, quat = probe._read()
        np.testing.assert_array_equal(base, i)
        np.testing.assert_array_equal(positions[1], base)
        assert quat[0] == -i
    probe.links.matches = lambda entity: False
    with pytest.raises(RuntimeError, match="terrain buffers"):
        probe._read()
