from pathlib import Path
import runpy
import subprocess

import numpy as np
import pytest

from workbench.research.experiments import go2_compound_trial


@pytest.fixture(scope='module')
def probe(tmp_path_factory):
    source = Path(go2_compound_trial.__file__)
    dest = tmp_path_factory.mktemp('ramp') / source.name
    subprocess.run(['patch','--batch','--forward','--fuzz=0','-o',str(dest),str(source)],
                   input=source.with_name('go2_lateral_ramp_probe.patch').read_bytes(),check=True)
    return runpy.run_path(str(dest))


@pytest.mark.parametrize('start', [0,1])
@pytest.mark.parametrize('curve', [-1,0,1])
def test_monotone_fixed_deadline_and_discrete_integral(start,curve,probe):
    lateral_ramp = probe['lateral_ramp']
    ages = np.arange(start, 25, 2)
    samples = np.array([lateral_ramp(k,curve) for k in ages])
    linear = np.maximum(0, 1.-ages/24.)
    if curve == 0:
        np.testing.assert_array_equal(samples,linear)
    assert samples.sum() == pytest.approx(linear.sum(),abs=1e-12)
    assert np.all(np.diff(samples) < 0.)
    assert lateral_ramp(0,curve) == 1. and lateral_ramp(24,curve) == lateral_ramp(100,curve) == 0.


@pytest.mark.parametrize('override', [dict(key="AE"),dict(split="train"),dict(train_block=0),
    dict(lateral_ramp_probe=True),dict(lateral_ramp_probe=2),dict(evidence={}),dict(boot=False)])
def test_probes_excluded_from_training_and_acceptance(override,probe):
    registration = probe['registration']
    case = dict(split="development", key="AQ", path="D2", boot=True,
                guarded_landing=True, lateral_ramp_probe=1)
    assert registration(case, 'trial', '')[0] == case
    with pytest.raises(ValueError, match='Ramp probes'):
        registration(dict(case,**override),'trial','')
    with pytest.raises(ValueError, match='Ramp probes'):
        registration(case,'trial','frozen')
