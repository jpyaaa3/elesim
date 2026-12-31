import hashlib

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_linear_load import rail_certificate, rail_path
from workbench.research.experiments.go2_gen2_payload import compose_urdf


def test_full_rail_time_and_bends():
    q=rail_path([-.02,-1.57,-.01,-.45],65,200)
    assert len(q)==901 and q[381,0]==pytest.approx(-.085)
    np.testing.assert_array_equal(q[181:582],q[181:582][::-1])
    assert not np.ptp(q[:,1:],axis=0).any() and not np.ptp(q[581:],axis=0).any()
    for span,half in [(66,200),(14,200),(65,211)]:
        with pytest.raises(ValueError):
            rail_path(q[0],span,half)


def test_loaded_certificate_is_bound_to_entire_stroke():
    q,cert=rail_certificate(65,200)
    stamp=hashlib.sha256(q.tobytes()).hexdigest()
    assert stamp==cert["path_sha256"] and min(cert["clearance_margin_mm"])>0
    _,loaded=compose_urdf("H",.5,approval=cert,path_sha256=stamp)
    assert loaded["payload"]["mass_kg"]==.5
    with pytest.raises(ValueError):
        compose_urdf("H",.5,approval=cert,path_sha256=hashlib.sha256(q[:-1].tobytes()).hexdigest())
    with pytest.raises(ValueError):
        rail_certificate(65,90)


def test_loaded_motion_schedule_and_rejections():
    from workbench.research.support.go2_gen2_carry_plan import rail_panels
    from workbench.research.experiments.go2_gen2_carry import commanded_path, validate
    groups=dict(rail_panels())
    assert len(groups)==4 and all(len(plan)==8 for plan in groups.values())
    for plan in groups.values():
        c=plan[0]
        samples=commanded_path(c)
        assert np.array_equal(samples[181:582],c["gen2_probe"]["q"])
        assert np.ptp(samples[581:],axis=0).max()==0.
        assert samples[381,0]==pytest.approx(-.085)
        assert hashlib.sha256(samples.tobytes()).hexdigest()==c["gen2_carry"]["certificate"]["path_sha256"]
        for changes in [dict(n=421),dict(gen2_dynamic_support="gravity"),dict(dynamic=False),
                        dict(gen2_probe=dict(c["gen2_probe"],pulse_tick=90))]:
            with pytest.raises(ValueError):
                validate(dict(c,**changes))


def test_stage_two_strokes_vary_at_fixed_plant_within_drive_limits():
    from workbench.research.support.go2_gen2_development import settings
    from workbench.research.support.go2_gen2_strokes import strokes
    vmax, amax = (v[0] for v in settings())
    masses = set()
    for seed in range(256):
        cases = list(strokes(seed))
        assert cases == list(strokes(seed))
        assert len({x[0] for x in cases}) == 8
        assert len({x[2:] for x in cases}) == 1
        for span, half, tip, cylinder in cases:
            masses.add((tip,cylinder))
            assert 1 <= tip <= 250 and 1 <= cylinder <= 500
            assert 15 <= span <= 65 and 2*half <= 420
            assert .2 <= 1.875 * span / 1000 / (.01*half) / vmax <= .5
            assert 10 / np.sqrt(3) * span / 1000 / (.01*half)**2 <= amax
    assert len(masses) > 240
