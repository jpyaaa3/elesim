"""Static Go2 E3 terrain and post-run measurements for the offline 100 Hz trial.

The world is never translated during a trial. The actor can observe foot loads
and positions. The independently interpolated collision map is reserved for
the body-height safety check and offline audit.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

if __package__:
    from .go2_robust_heading import ContactDatum, _shift
    from .go2_robust_reserve_cases import TERRAIN, require, terrain_height, velocity
else:
    from go2_robust_heading import ContactDatum, _shift
    from go2_robust_reserve_cases import TERRAIN, require, terrain_height, velocity


RADIUS = .022  # Collision sphere about the center reported by HomeGait.sample.
MESH_TOL = 3.e-6  # Float32 Genesis world-space height query vs CPU interpolation.


class Course:
    """One precommitted height field in start-frame Cartesian coordinates."""

    def __init__(self, t):
        self.spec = dict(t)
        require(t['kind'] in TERRAIN and t['axis'] in ('W', 'S', 'A', 'D')
                and t['grid_m'] == .025 and t['frame'] == 'start', 'unknown E3 geometry')
        self.dx = t['grid_m']
        self.along = np.sign(velocity(t['axis'])[:2])
        self.left = np.array([-self.along[1], self.along[0]])
        # 2 m rearward and sideways clearance, 2.5 m beyond nominal release.
        longitudinal = np.arange(-80, 321)*self.dx
        transverse = np.arange(-80, 81)*self.dx
        field = np.array([[terrain_height(t, x, y) for y in transverse]
                          for x in longitudinal], dtype=np.float32)
        if self.along[0] < 0 or self.along[1] < 0:
            field = field[::-1]
        if self.left[0] < 0 or self.left[1] < 0:
            field = field[:, ::-1]
        if self.along[1]:
            field = field.T
        self.grid = np.ascontiguousarray(field)
        self.origin = np.where(self.along < 0, -8., -2.)
        self.maximum = self.origin + (np.array(self.grid.shape)-1)*self.dx
        self.probes = np.array([[x, y] for x in (0., .65, 1., 1.35, 2.875, 3.7, 4.2, 5.5)
                                for y in (-.3, 0., .3)]) @ np.stack([self.along, self.left])

    def contains(self, xy):
        return np.all((xy >= self.origin) & (xy <= self.maximum), axis=-1)

    def interpolate(self, xy):
        """Match Genesis heightfield's anti-diagonal in each collision cell."""
        p = (np.clip(xy, self.origin, self.maximum)-self.origin)/self.dx
        ij = np.minimum(p.astype(int), np.array(self.grid.shape)-2)
        i, j = np.moveaxis(ij, -1, 0)
        x, y = np.moveaxis(p-ij, -1, 0)
        z = self.grid
        a, b, c, d = z[i, j], z[i+1, j], z[i, j+1], z[i+1, j+1]
        return np.where(x+y <= 1., a+x*(b-a)+y*(c-a), d+(1.-x)*(c-d)+(1.-y)*(b-d))

    def body_height(self, xy):
        """Scalar equivalent of interpolate() in the timed safety path."""
        ux = min(max((float(xy[0])-self.origin[0])/self.dx, 0.), self.grid.shape[0]-1)
        uy = min(max((float(xy[1])-self.origin[1])/self.dx, 0.), self.grid.shape[1]-1)
        i, j = min(int(ux), self.grid.shape[0]-2), min(int(uy), self.grid.shape[1]-2)
        x, y = ux-i, uy-j
        z = self.grid
        b, c = float(z[i+1, j]), float(z[i, j+1])
        if x+y <= 1.:
            return (1.-x-y)*float(z[i, j]) + x*b + y*c
        return (x+y-1.)*float(z[i+1, j+1]) + (1.-x)*c + (1.-y)*b

    def morph(self, gs):
        # The height field is in metres, including signed downhills. Genesis
        # stores terrain_hf in metres and applies pos to the grid's first node.
        return gs.morphs.Terrain(height_field=self.grid.copy(), horizontal_scale=self.dx,
                                 vertical_scale=1., pos=(*self.origin, 0.), visualization=False)


def _numpy(x):
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _query(floor, points):
    xy = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 2)
    return _numpy(floor.get_terrain_height(xy)).reshape(points.shape[:-1])


def _same(actual, expected, why, tolerance=MESH_TOL):
    require(actual.shape == expected.shape and np.allclose(actual, expected, atol=tolerance, rtol=0.),
            why)


class TerrainRun:
    """A single fixed collision entity, separate from the normal plane plant."""

    def __init__(self, ab, course):
        self.ab = ab
        self.course = course
        self.floor = None

    def build_plant(self, urdf, lanes=0):
        # Mirror go2_flat_ab.build_plant. Retain the existing build_independent
        # solver tripwire, physical parameters, 4 substeps and 50 Newton iterations.
        require(lanes == 0 and self.floor is None, 'single unbatched E3 plant')
        ab, t = self.ab, self.course
        gs = ab.gs
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=.01, substeps=4),
            rigid_options=gs.options.RigidOptions(constraint_solver=gs.constraint_solver.Newton,
                                                 iterations=50, noslip_iterations=0,
                                                 max_collision_pairs=256, max_contacts=512),
            show_viewer=False)
        self.floor = ab.trial_floor = scene.add_entity(t.morph(gs))
        robot = scene.add_entity(gs.morphs.URDF(
            file=str(urdf), visualization=False, pos=(0., 0., .32), fixed=False,
            merge_fixed_links=False, default_armature=0., decompose_robot_error_threshold=.15))
        scene.build(n_envs=lanes)
        self.floor.set_friction(.01)
        ab.apply_link_friction(robot, arm=.5, feet=.8)
        _same(_numpy(self.floor.terrain_hf), t.grid, 'unexpected built height field')
        self.before = _query(self.floor, t.probes)
        _same(self.before, t.interpolate(t.probes), 'built surface differs from registered terrain')

        def index(name):
            return int(np.asarray(robot.get_joint(name).dofs_idx_local).reshape(-1)[0])

        legs = [index(f'{leg}_{joint}_joint') for joint in ('hip', 'thigh', 'calf')
                for leg in ('FL', 'FR', 'RL', 'RR')]
        names = [j.attrib['name'] for j in ET.parse(urdf).findall('joint')
                 if j.attrib['name'].startswith('j_') and j.attrib['type'] != 'fixed']
        return scene, robot, legs, names, [index(name) for name in names]

    def reset(self, ref):
        self.sensor = ContactDatum(ref)
        self.stand = self.sensor.standing.copy()
        self.positions = []
        self.estimates = []

    def observation(self, sample):
        return self.sensor.observation(sample)

    def audit(self, k, sample):
        require(k == len(self.positions), 'terrain measurement row skipped')
        self.positions.append(np.vstack((sample.pos, sample.feet[0])))
        self.estimates.append(self.sensor.datum)
        return _shift(sample, self.course.body_height(sample.pos[0, :2]))

    def export(self):
        # Read live solver geometry in one batch outside the timed control loop.
        world = np.asarray(self.positions)
        points = world[:, :, :2]
        ground = _query(self.floor, points)
        after = _query(self.floor, self.course.probes)
        return dict(terrain_world=world, terrain_ground=ground, terrain_estimate=self.estimates,
                    terrain_grid=_numpy(self.floor.terrain_hf), terrain_neutral=self.stand,
                    terrain_probes=np.stack((self.before, after)))


def terrain_setup(ab, plan, boot):
    """Call once before build_independent. The regular flat boot is untouched."""
    specs = [c.get('physical', {}).get('terrain', {'kind': 'flat'}) for c in plan]
    if all(t['kind'] == 'flat' for t in specs):
        require(not any(c.get('suite') == 'E3' for c in plan), 'E3 cannot use a plane')
        return None
    require(boot and all(t == specs[0] for t in specs), 'one immutable E3 terrain per process')
    require(all(c['key'] == t['axis'] and not c.get('domain') and c.get('path') != 'A'
                for c, t in zip(plan, specs)), 'unmatched terrain conditions')
    trial = TerrainRun(ab, Course(specs[0]))
    ab.build_plant = trial.build_plant
    return trial

def terrain_checks(z, condition):
    """Recheck raw geometry, exposure and flat completion before crediting a pass.

    Invalid or missing evidence raises. A controller that leaves the track,
    stops too early or misses its window is an observed failure.
    """
    c = condition
    t = c['physical']['terrain']
    course = Course(t)
    rows = np.asarray(z['rows'])
    world = np.asarray(z['terrain_world'])
    ground = np.asarray(z['terrain_ground'])
    k, n = len(rows), c['n']
    require(0 < k <= n+221 and np.array_equal(rows[:, 0], np.arange(k)), 'terrain timeline')
    require(world.shape == (k, 5, 3) and ground.shape == (k, 5)
            and np.isfinite(world).all(), 'terrain observations')
    _same(np.asarray(z['terrain_grid']), course.grid, 'changed collision terrain')
    expected = course.interpolate(course.probes)
    _same(np.asarray(z['terrain_probes']), np.stack((expected, expected)), 'moving collision terrain')
    xy = world[..., :2]
    inside = course.contains(xy)
    local = course.interpolate(xy)
    _same(ground[inside], local[inside], 'solver terrain query mismatch')
    observed = world.copy()
    observed[:, :, 2] -= local[:, :1]
    _same(rows[:, 1:4], observed[:, 0], 'body height or translation')
    _same(rows[:, 44:56].reshape(k, 4, 3), observed[:, 1:], 'foot height or translation')
    q = xy @ course.along
    force = rows[:, 10:14]
    loaded = force > 5.
    # Contact measurements use actual sampled sphere centers and solver heights.
    clearance = world[:, 1:, 2]-ground[:, 1:]-RADIUS
    neutral = np.asarray(z['terrain_neutral'])
    require(neutral.shape == (4,) and np.max(abs(neutral-RADIUS)) <= .002,
            'wrong standing foot reference')
    level = 0.
    estimate = []
    for contact, centers in zip(loaded, world[:, 1:, 2]):
        if contact.any():
            value = float(np.median((centers-neutral)[contact]))
            level = 0. if abs(value) <= .01 else value
        estimate.append(level)
    _same(np.asarray(z['terrain_estimate']), np.asarray(estimate), 'contact vertical reference')
    errors = []

    def check(mask, why, begin=0):
        bad = np.flatnonzero(~mask)
        if bad.size:
            errors.append((int(bad[0])+begin, why))

    check(inside.all(axis=1), 'terrain_boundary')
    if (not loaded[0].all() or not rows[0, 9] or q[0].max()+RADIUS > t['start_m']
            or np.max(abs(clearance[0])) > .01):
        errors.append((0, 'terrain_initial_contact'))
    tracking = [w for w in c['windows'] if w['kind'] == 'terrain']
    require(len(tracking) == 1, 'expected one terrain window')
    a, b = tracking[0]['start'], tracking[0]['end']
    lo, hi = t['core_window_m']
    check((q[a:b, 0] >= lo) & (q[a:b, 0] <= hi), 'terrain_tracking_window', a)
    # The command is released on a predeclared tick, independent of progress.
    check((q[n:, 1:] >= t['exit_m']+RADIUS).all(axis=1), 'terrain_flat_end', n)
    exposure = loaded & (q[:, 1:] >= lo) & (q[:, 1:] <= hi)
    exposure &= inside[:, 1:] & (abs(clearance) <= .01)
    hits = exposure[:min(n, k)].sum(axis=0)
    if k > n and not np.all(hits):
        errors.append((n, 'terrain_missing_contact'))
    if k < n+221:
        errors.append((k-1, 'terrain_incomplete'))
    static = np.flatnonzero((q[:, 1:] >= t['exit_m']+RADIUS).all(axis=1))
    deviation = np.abs(clearance[loaded & inside[:, 1:]])
    info = dict(kind=t['kind'], axis=t['axis'], hits=hits.tolist(), window=[a, b],
                release_m=float(q[n, 0]) if k > n else None,
                final_flat_tick=int(static[0]) if static.size else None,
                peak_loaded_clearance_mm=float(1000*deviation.max(initial=0.)),
                end_ground_m=float(t['end_height_m']),
                sensor_peak_mm=float(1000*np.abs(estimate).max(initial=0.)))
    return info, sorted(errors)


def development():
    """Four named development fixtures, with no access to sealed E3 draws."""
    from .go2_repair_evaluation import controller
    from .go2_robust_reserve_cases import _hashes, _scoring, _sensors, _three

    for i, (shape, key) in enumerate(zip(TERRAIN, 'WSAD')):
        c = dict(suite='E3', split='dev', group=shape, draw=0, key=key,
                 name=f'dev-terrain-{shape}-{key}', boot=True, seed=1216300+i,
                 noise_seed=1216400+i, cmd=velocity(key), switch=[], tail=220,
                 mu=1., gyro_sigma=0., gain=1., delay=0, pose='home', dynamic=False,
                 physical=dict(upper_mass_kg=4.5, com_mm=[0., 0.],
                               foot_friction=[.8]*4, leg_gain=[1.]*4),
                 events=[])
        _three(c, 1)
        _sensors(c, None)
        c['windows'] = _scoring(c)
        c.update(_hashes(c))
        yield 'terrain'+shape.capitalize(), controller(c, 'D2', None)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for key, case in development():
        payload = (json.dumps([case], sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
        path = args.out/(key+'.json')
        if path.exists():
            require(not path.is_symlink() and path.read_bytes() == payload,
                    'terrain development plan already exists with different content')
        else:
            with path.open('xb') as stream:
                stream.write(payload)
        print(sha256(payload).hexdigest(), path)


if __name__ == '__main__':
    main()
