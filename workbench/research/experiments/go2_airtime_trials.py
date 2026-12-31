"""Register eight forward Home brakes and four additional friction pairs."""
import argparse
import json
from pathlib import Path

from .go2_compound_registry import digest
from .go2_lateral_validation import PARENT, save_once


CASES = (61,138,145,150,9,44,120,149)
FRICTION = ((138,.992413), (138,1.007587), (150,.994173), (150,1.005827))


def changed(c):
    if (c['group'] != 'R' or c['path'] != 'RFixed' or c['key'] != 'W'
            or not c['r_home'] or not c['repair_home'] or 'r_airtime' in c):
        raise ValueError('Expected an unmodified forward Home case')
    return dict(c,name='catch-'+c['name'],r_airtime=True)


def plans(cases):
    by_name = {c['name']:c for c in cases}
    base = {i:by_name[f'full-R-RFixed-W-{i:03d}'] for i in CASES}
    used = {c.get('mu',1.) for c in cases}
    test = []
    for j,(i,mu) in enumerate(FRICTION):
        if not .99 <= mu <= 1.01 or mu in used:
            raise ValueError('Unexpected or repeated friction')
        used.add(mu)
        c = dict(base[i],name=f'mu{round(1.e6*mu)}-'+base[i]['name'],mu=mu)
        pair = [c,changed(c)]
        test.extend(pair[::-1] if j%2 else pair)
    return list(base.values()),{'airtimeDev':[changed(c) for c in base.values()],
                                'airtimeTest':test}


def registered(root):
    file = root/'sealed/plan.json'
    freeze = json.loads((root/'sealed/freeze.json').read_text())
    if (freeze['id'] != PARENT or freeze['weights']
            or digest(file) != freeze['files']['sealed/plan.json']):
        raise ValueError('Different original study')
    return plans(json.loads(file.read_text()))


def register(root):
    _, groups = registered(root)
    dest = root/'airtime'
    for folder in ('plans','checks'):
        (dest/folder).mkdir(parents=True,exist_ok=True)
    save_once(dest/'checks/reserved.json', (c for group in groups.values() for c in group))
    for name, group in groups.items():
        file = dest/'plans'/(name+'.json')
        save_once(file,group)
        print(file,len(group),digest(file))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    register(parser.parse_args().root)
