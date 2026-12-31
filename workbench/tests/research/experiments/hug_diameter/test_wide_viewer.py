"""Offline viewer packing, geometry and controls without a GPU or a network."""
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import wide_viewer as viewer


def probe(**kwargs):
    row = dict(diameter_mm=50., point=2, xy_mm=[-85., 187.], q_deg=[-69., -175.], method='small',
               split='tolerance', success=True, reason='success', free=True, planted=True,
               would_abort=False, dx=-1., dy=2., dD=-5., estimated_diameter_mm=55.,
               measured_xy_mm=[-84., 185.], hold_s=5., slip_mm=4., feature='side', root=1, rank=0,
               initial_gap_mm=1., initial_overlap=False)
    row.update(kwargs)
    row.setdefault('capture', row['success'] and not row['would_abort'] and not row['initial_overlap'])
    return row


def test_offsets_and_packing():
    row = probe()
    assert dict(zip(viewer.FIELDS, viewer.measurement(row))) == row
    for bad in (probe(dD=5), probe(dx=1), probe(dy=-2), probe(free='free'), probe(success=0),
                probe(xy_mm=[float('nan'), 0]), probe(success=None, reason=''),
                probe(would_abort=True, capture=True), probe(initial_gap_mm=-.1),
                probe(initial_gap_mm=-.1, initial_overlap=True, capture=True),
                probe(method='wide', capture=None), probe(success=None, reason='blocked', capture=True)):
        with pytest.raises(ValueError):
            viewer.measurement(bad)
    h = viewer.render({'rows': [viewer.measurement(probe(method='</script><img onerror=bad>'))]})
    assert '</script><img' not in h and r'\u003c/script>' in h
    assert 'https://' not in h and '/*PAYLOAD*/' not in h


def test_run_length_records_holes_multiplicity_and_negative_half_pixels():
    raster = dict(area_step_mm=.5, xy_mm=np.array([[-1.75, .25], [-1.25, .25], [-.25, .25],
                                                    [-.75, .75], [-.25, .75]]),
                  pixel_id=np.array([0, 1, 2, 2, 3, 4]),
                  q_deg=np.array([[.1, .1], [.2, .2], [2, 2], [.4, .2], [2, 2], [.1, .1]]))
    assert viewer.xy_runs(raster, [[0, 0], [1, 0], [0, 1]]) == [
        [-4, 0, 2, 1], [-1, 0, 1, 1], [-2, 1, 1, 0], [-1, 1, 1, 1]]


def test_fixed_aliases_share_rows_without_reusing_a_method():
    fixed = probe(split='nominal', diameter_mm=150., method='wide', free=False, planted=False, aliases=['relief'])
    shared = dict(fixed, split='control', method='d150', aliases=['phase', 'brace', 'd150'])
    free = dict(fixed, free=True, planted=True)
    assert viewer.control_views([fixed, shared, free]) == [[0, 'relief'], [1, 'phase'], [1, 'brace']]
    with pytest.raises(ValueError, match='Duplicate'):
        viewer.control_views([shared, dict(fixed, aliases=['phase'])])
    with pytest.raises(ValueError, match='out-of-domain'):
        viewer.control_views([dict(shared, diameter_mm=155.)])


@pytest.mark.skipif(shutil.which('node') is None, reason='Node.js unavailable')
def test_visualization_state_and_signed_probe():
    rows = [probe(), probe(xy_mm=[-83., 185.], dx=1., dy=0., success=False, reason='fault'),
            probe(xy_mm=[-82., 185.], dx=2., dy=0., initial_overlap=True, initial_gap_mm=-.5),
            probe(split='nominal', diameter_mm=55., would_abort=True),
            probe(split='blind', diameter_mm=83.424, success=None, reason='blocked'),
            probe(split='blind', diameter_mm=83.424, rank=1, xy_mm=[-81., 195.]),
            probe(split='blind', diameter_mm=83.43, success=False, reason='fault'),
            probe(split='control', diameter_mm=150., method='d150', free=False, planted=False,
                  aliases=['d150', 'phase', 'brace'])]
    cut = dict(d=55, q=[[-69, -175]], v=[[-75, -179], [-70, -179], [-70, -175]],
               spans=[[-84, 185, 3, 1]], spacing=1., step=1., area=3., covered=3.,
               qArea=1, contact=[[2, 0, [-69, -175], [-84, 185], 'side', 1, .1, 4, 5, 6]])
    data = dict(fields=viewer.FIELDS, contactFields=viewer.CONTACT, cuts=[cut],
                rows=[viewer.measurement(r) for r in rows], controlViews=viewer.control_views(rows), hashes={})
    source = Path(viewer.__file__).with_suffix('.js').read_text()
    script = r"""
const assert = require('node:assert/strict');
const data = """ + json.dumps(data) + r""";
const seen = {};
const mock = id => ({
  value: id==='rank'?'0':'', textContent:'', innerHTML:'',
  replaceChildren(...arr){this.value=arr[0]?.value ?? '';},
  setAttribute(){}, querySelectorAll(){return [];}, addEventListener(){}
});
global.document = {
  getElementById(id){return seen[id] ??= mock(id);},
  createElement(){return mock('span');}
};
global.Option = class {constructor(label,value){this.value=value;}};
global.requestAnimationFrame=fn=>fn();
start(data);
assert.equal(seen.split.value,'nominal');
assert.match(seen.stats.innerHTML,/0 \/ 1/);
assert.match(seen.stats.innerHTML,/1 \/ 1/);
assert.match(seen.xy.innerHTML,/circle/);
assert.match(seen.space.innerHTML,/polygon/);
const before=seen.space.innerHTML;
seen.space.onkeydown({key:'ArrowLeft',preventDefault(){}});
assert.notEqual(before,seen.space.innerHTML);
seen.slice.onclick();
assert.match(seen.space.innerHTML,/q₃ · °/);
seen.reset.onclick();
seen.split.value='tolerance'; seen.split.onchange();
assert.equal(seen.tolerance.hidden,false);
assert.equal(seen.errorD.value,'-5');
assert.match(seen.capture.innerHTML,/#c7442a/);
assert.match(seen.capture.innerHTML,/#007a66/);
assert.match(seen.capture.innerHTML,/#7842ab/);
assert.match(seen.stats.innerHTML,/2 \/ 3/);
assert.match(seen.stats.innerHTML,/1 \/ 3/);
assert.match(seen.captureInfo.textContent,/초기 투영 겹침 1건/);
assert.match(seen.matrix.innerHTML,/>1\/3</);
seen.nextPoint.onclick();
assert.match(seen.focusBody.innerHTML,/-83, 185/);
seen.nextPoint.onclick();
assert.match(seen.focusBody.innerHTML,/5초 유지 · 초기 투영 겹침/);
assert.match(seen.focusBody.innerHTML,/-0\.5/);
seen.split.value='blind'; seen.split.onchange();
assert.match(seen.focusBody.innerHTML,/blocked/);
assert.equal(seen.diameter.textContent,'83.424');
assert.match(seen.matrix.innerHTML,/D83\.424/);
assert.match(seen.matrix.innerHTML,/D83\.43/);
assert.equal(seen.rank.value,'all');
seen.nextPoint.onclick();
assert.match(seen.focusTitle.textContent,/#2\+1/);
seen.rank.value='1'; seen.rank.onchange();
assert.match(seen.focusBody.innerHTML,/-81, 195/);
assert.doesNotMatch(seen.matrix.innerHTML,/D83\.43/);
assert.equal(seen.slice.disabled,true);
seen.split.value='control'; seen.split.onchange();
assert.match(seen.matrix.innerHTML,/data-method="phase"/);
assert.match(seen.matrix.innerHTML,/data-method="brace"/);
seen.method.value='brace'; seen.method.onchange();
assert.match(seen.focusBody.innerHTML,/d150/);
assert.match(seen.stats.innerHTML,/1 \/ 1/);
assert.match(seen.meta.textContent,/입력 8건/);
seen.split.value='geometry'; seen.split.onchange();
assert.equal(seen.records.hidden,true);
assert.equal(seen.heat.hidden,true);
for(const e of Object.values(seen)) assert.doesNotMatch(e.innerHTML,/NaN|undefined/);
"""
    subprocess.run(['node'], input=source + script, check=True, text=True, timeout=12)
