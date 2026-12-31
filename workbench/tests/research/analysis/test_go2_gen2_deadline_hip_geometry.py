import pytest

from workbench.research.analysis import go2_gen2_deadline_hip_geometry as hip


@pytest.mark.parametrize("pin", ["URDF_SHA", "OBJ_SHA"])
def test_changed_collision_input_is_rejected(monkeypatch, pin):
    monkeypatch.setattr(hip, pin, "0" * 64)
    hip._geometry.cache_clear()
    with pytest.raises(ValueError, match="collision model changed"):
        hip.contact("FL", 0.)


@pytest.mark.parametrize("side, sign", [("FL", 1), ("FR", -1)])
def test_original_plate_radial_margins_and_first_outward_hit(side, sign):
    for angle, margin_mm in ((.45338124, 4.343244), (.46176085, 3.829408), (.45967597, 3.957579)):
        result = hip.contact(side, sign * angle)
        assert not result.overlap
        assert 1000 * result.radial_margin_m == pytest.approx(margin_mm, abs=1.e-6)
    clear, hit = hip.first_overlap(side, tolerance=1.e-7)
    assert sign * clear < .5225502554 < sign * hit
    assert 0 < sign * (hit - clear) <= 1.e-7
    assert not hip.contact(side, clear).overlap
    assert hip.contact(side, hit).overlap


def test_clipping_finds_interior_hit_and_distinguishes_collapsed_projection():
    # No vertex is in the slab, but the clipped triangle contains the axis.
    triangle = [(-1., .05, -1.), (1., .05, -1.), (0., .11, 1.)]
    polygon = hip._clip(hip._clip(triangle, .06, 1), .10, -1)
    assert len(polygon) == 4
    assert hip._distance(polygon) == 0.
    assert hip._distance([(2., .06, 0.), (3., .07, 0.), (2., .10, 0.)]) == 2.


def test_invalid_hip_inputs():
    with pytest.raises(ValueError):
        hip.contact("RL", 0.)
    with pytest.raises(ValueError):
        hip.contact("FR", float("nan"))
    with pytest.raises(ValueError):
        hip.first_overlap("FL", 0.)
