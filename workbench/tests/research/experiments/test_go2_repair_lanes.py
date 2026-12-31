import json
from hashlib import sha256

import pytest

from workbench.research.experiments.go2_repair_lanes import checked_plans


def plans(root, *rows):
    manifest = dict(boot=['left','right'], counts={}, files={})
    for name, case in zip(manifest['boot'],rows):
        f = root / (name+'.json')
        f.write_text(json.dumps([dict(path='D2',**case)]))
        manifest['files']['sealed/'+f.name] = sha256(f.read_bytes()).hexdigest()
        manifest['counts'][name] = 1
    (root/'freeze.json').write_text(json.dumps(manifest))
    return manifest['boot']


def test_separate_non_timing_workers(tmp_path):
    queue = plans(tmp_path,dict(name='a'),dict(name='b'))
    assert [f.stem for f in checked_plans(tmp_path,queue)] == queue
    for pair in (['left','left'],['left','oldF']):
        with pytest.raises(ValueError):
            checked_plans(tmp_path,pair)
    (tmp_path/'right.json').write_text('[]')
    with pytest.raises(ValueError,match='Plan changed'):
        checked_plans(tmp_path,queue)


def test_refuse_shared_outputs(tmp_path):
    for a,b in [(dict(name='a'),dict(name='a')),
                (dict(name='a',domain='H3'),dict(name='b',domain='H3'))]:
        with pytest.raises(ValueError):
            checked_plans(tmp_path,plans(tmp_path,a,b))
