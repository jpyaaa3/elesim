"""Mount one alternate plate in a temporary, simulation-only assembly tree."""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import tempfile
import xml.etree.ElementTree as ET

PLATE = 'assets/plate/plate_mesh.obj'
OLD = '1c3453d8160a462218a8b9ce6e0d1c3c58d33d0a9a5ff22e3b1f15d5580ad1d3'
NEW = '9fea24abf554a3f5f06c2d877120d9bca5c1d0e10ca874a458d027362c6206b1'
ROBOT = 'a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157'
ARM = '085b5ed0de258eb1a3182109f2f14b3e238b0328aad165d48eab50d2b52811ec'


def hashes(folder):
    urdf = 'robot.physics.urdf'
    files = {urdf, 'arm.physics.urdf'}
    for mesh in ET.parse(folder/urdf).findall('.//collision/geometry/mesh'):
        name = mesh.attrib['filename']
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('external collision geometry')
        files.add(name)
    return {f: sha256((folder/f).read_bytes()).hexdigest() for f in sorted(files)}


def prepare(origin, target, plate):
    before = hashes(origin)
    if (before[PLATE],before['robot.physics.urdf'],before['arm.physics.urdf']) != (OLD,ROBOT,ARM):
        raise ValueError('unexpected original assembly')
    for filename in ('robot.physics.urdf', 'arm.physics.urdf'):
        shutil.copyfile(origin/filename, target/filename)
    (target/PLATE).parent.mkdir(parents=True)
    for child in (origin/'assets').iterdir():
        if child.name != 'plate':
            (target/'assets'/child.name).symlink_to(child.resolve())
    shutil.copyfile(plate, target/PLATE)
    after = hashes(target)
    if after != {**before, PLATE: NEW}:
        raise ValueError('unexpected mesh substitution')
    return dict(original=before, current=after)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='go2-plate-') as tmp:
        model = Path('/opt/elesim/data/models/assemblies/zed-mini')
        record = prepare(model, Path(tmp), Path('/trial/plans/plate_mesh.obj'))
        print('PLATE_RECORD',json.dumps(record, sort_keys=True),flush=True)
        os.environ['GO2_TRIAL_MODEL_DIR'] = tmp
        runpy.run_path(str(Path(__file__).with_name('go2_compound_trial.py')), run_name='__main__')
