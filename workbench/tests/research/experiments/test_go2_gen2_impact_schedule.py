"""Training budgets, material authorization and isolation of force inputs."""
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_impact import REGIONS, Impact
from workbench.research.experiments.go2_gen2_surface import surface
from workbench.research.support.go2_gen2_impact_schedule import (
    BUDGETS, KEYS, PHASES, SEEDS, practice, split_floor)
from workbench.research.support.go2_gen2_stage_two_development import scene_id


@pytest.mark.parametrize("seed", SEEDS)
def test_signed_block(seed):
    for epoch in range(12):
        rows = practice(seed, epoch)
        assert rows == practice(seed, epoch)
        assert len({r.release for r in rows}) == len(rows) == 52
        totals, tiers, regions = Counter(), Counter(), Counter()
        for row in rows:
            group = "new" if row.group in PHASES else row.group
            totals[group] += row.signed_ticks
            if group == "new":
                tiers[row.band] += row.signed_ticks
            if group == "retain":
                assert not row.region
                continue
            regions[row.region] += 1
            event = Impact(row.region, "base", (.1, 0., 0.), 100, row.width, row.impulse_ns, row.vector)
            f = event.forces(4)
            assert not f[:, 2].any()
            assert np.linalg.norm(f.sum(0)*.01) == pytest.approx(row.impulse_ns)
        assert totals == BUDGETS and sum(totals.values()) == 76800
        assert tiers == {"expanded": 23040, "boundary": 11520, "full": 11520}
        assert regions == {region: 7 for region in REGIONS}
        for phase in PHASES:
            assert Counter(r.key for r in rows if r.group == phase) == Counter(KEYS)


def test_nominal_drives_do_not_repeat_across_seeds():
    for epoch in range(12):
        drives = [scene_id(dict(key=r.key, n=r.release))
                  for seed in SEEDS for r in practice(seed, epoch)]
        assert len(set(drives)) == 104


def test_mirror_shift_and_force_identity():
    event = dict(region="front_leg", link="FL_calf", point_local_m=[.02, .01, .05],
                 outward_local=[1.,0.,0.], start=120, requested_ticks=12, impulse_ns=.5,
                 direction_world=[0., 1., 0.])
    c = dict(key="WQ", n=420, tail=300, gen2_surface=split_floor(SEEDS[0], 0, 0),
             gen2_impacts=dict(stage=4, events=[event], trace_substeps=True))
    pin = scene_id(c)
    mirror = deepcopy(c)
    mirror["key"] = "WE"
    mirror["gen2_surface"]["normal"][1] = -1.
    mirror["gen2_impacts"]["events"][0].update(link="FR_calf", point_local_m=[.02,-.01,.05],
                                              direction_world=[0.,-1.,0.])
    assert scene_id(mirror) == pin
    mirror["gen2_surface"]["normal"][1] = 1.
    assert scene_id(mirror) != pin
    c["gen2_impacts"]["trace_substeps"] = False
    event["start"] += 7
    assert scene_id(dict(c, n=427, cmd=[0.,0.,0.], switch=[[7,[.8,0.,.8]]])) == pin
    assert scene_id(c) != pin
    event["start"] -= 7
    for change in (dict(link="FR_calf"), dict(point_local_m=[.03,.01,.05]),
                   dict(direction_world=[0.,-1.,0.]), dict(impulse_ns=.4), dict(requested_ticks=13)):
        assert scene_id(dict(c, gen2_impacts=dict(c["gen2_impacts"], events=[dict(event, **change)]))) != pin


def test_split_requires_stage_four():
    for slot in range(2):
        spec = split_floor(SEEDS[0], 0, slot)
        base = dict(path="D2", arm_diagnostics=True, gen2_surface=spec)
        with pytest.raises(ValueError):
            surface(base)
        with pytest.raises(ValueError):
            surface(dict(base, gen2_stage_three=True, gen2_stage_four=True))
        normal, offset, mu = surface(dict(base, gen2_stage_four=True))
        assert tuple(normal) == (0., 1.) and offset == 0.
        assert (mu[0] < mu[1]) == (slot == 0)
