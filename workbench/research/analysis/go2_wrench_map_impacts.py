"""Counterfactual impact layer on recorded, undisturbed Go2 trajectories.

No solver is run. Contact is sampled on a visible triangle at onset, fixed in
its link frame and transported by the original recorded motion. Directions
are prescribed disturbances, independent of the ray used to test visibility.
Values are whole-robot external loads, including when applied to a moving leg.
They are not estimates of a particular joint reaction or a resulting new gait.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_gen2_impact import Impact, REGIONS, direction
from ..support.go2_gen2_impact_surface import Surface


MODEL = Path(__file__).resolve().parents[3] / "payload/data/models/assemblies/zed-mini/robot.physics.urdf"
MODEL_HASH = "a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157"
WIDTH = 20


def _poses(z, start_tick):
    links = z["links"].tolist()
    ticks = z["held_ticks"]
    samples = z["held_samples"]
    n = len(links)
    begin = int(np.searchsorted(ticks, start_tick))
    window = slice(begin, begin + WIDTH)
    if (len(set(links)) != n or "base" not in links or start_tick < 0
            or samples.shape != (len(ticks), 14 + 7*n)
            or not np.array_equal(ticks[window], np.arange(start_tick, start_tick+WIDTH))
            or not np.isfinite(samples[window]).all()
            or z["domain_force"].size or z["g2_applied"].size):
        raise ValueError("expected 20 consecutive undisturbed registered poses")
    xyz = samples[window, 14:14+3*n].astype(float).reshape(WIDTH, n, 3)
    wxyz = samples[window, 14+3*n:].astype(float).reshape(WIDTH, n, 4)
    if not np.allclose(np.linalg.norm(wxyz, axis=2), 1., rtol=0., atol=1e-5):
        raise ValueError("invalid link orientations")
    return links, xyz, wxyz


def _transport(base_xyz, base_rotation, point_world, force_world):
    """Translate to the *base origin*, then rotate both vectors to its axes."""
    n = len(force_world)
    torque = np.cross(point_world[:n] - base_xyz[:n], force_world)
    inverse = base_rotation[:n].inv()
    wrench = np.zeros((WIDTH, 6))
    wrench[:n] = np.column_stack((inverse.apply(force_world), inverse.apply(torque)))
    return wrench


def _profiles(rng, count, stage):
    """Span both impulse endpoints, randomize duration independently."""
    high, low_ticks = (.9, 10) if stage == 4 else (2., 5)
    impulses = rng.permutation(np.linspace(.1, high, count))
    durations = rng.integers(low_ticks, WIDTH+1, size=count)
    if count >= 2:
        durations[:2] = [low_ticks, WIDTH]
        rng.shuffle(durations)
    modes = np.zeros(count, dtype=bool)
    if stage > 4:
        modes[::2] = True
        rng.shuffle(modes)
    for impulse, ticks, spherical in zip(impulses, durations, modes, strict=True):
        yield float(impulse), int(ticks), bool(spherical), direction(rng, spherical=spherical)


def sample_impacts(z, *, seed, start_tick, stage=5, points_per_region=2, directions=8):
    """Return column arrays, one row per pulse in all six regions.

    `z` is an authenticated public NPZ with link poses. Stage 4 uses horizontal
    directions only. Stage 5 uses half horizontal, half uniform sphere per
    point. Stage 6 uses the same pulse envelope as 5, so this function samples
    individual pulses only, never an entire stage 6 operation. Every tick in
    `wrench` is [Fx,Fy,Fz,Mx,My,Mz] (N, N m), padded with zeros to width 20.
    `peak` selects the first maximum of the force norm. `peak_tick` is absolute.
    """
    if (stage not in (4, 5, 6) or type(stage) is not int
            or not isinstance(start_tick, (int, np.integer))
            or type(points_per_region) is not int or points_per_region < 1
            or type(directions) is not int or directions < 2 or (stage > 4 and directions % 2)):
        raise ValueError("invalid impact panel or unbalanced direction count")
    if sha256(MODEL.read_bytes()).hexdigest() != MODEL_HASH:
        raise ValueError("unregistered collision geometry")
    start_tick = int(start_tick)
    links, xyz, wxyz = _poses(z, start_tick)
    base = links.index("base")
    body = Rotation.from_quat(wxyz[:, base][:, [1, 2, 3, 0]])
    surface = Surface(MODEL, links, xyz[0], wxyz[0])
    point_rng, force_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    records = []
    for region in REGIONS:
        for _ in range(points_per_region):
            contact = surface.sample(region, point_rng)
            local = tuple(contact["point_local_m"])
            owner = links.index(contact["link"])
            rot = Rotation.from_quat(wxyz[:, owner][:, [1, 2, 3, 0]])
            points = xyz[:, owner] + rot.apply(local)
            for j, (impulse, ticks, spherical, vector) in enumerate(_profiles(force_rng, directions, stage)):
                event = Impact(region, links[owner], local, start_tick, ticks, impulse,
                               vector, tuple(contact["outward_local"]))
                if j == 0:
                    surface.exposure(event)
                force = event.forces(stage)
                wrench = _transport(xyz[:, base], body, points, force)
                peak = int(np.argmax(np.linalg.norm(force, axis=1)))
                records.append(dict(
                    region=region, link=links[owner], collision=contact["collision"], face=contact["face"],
                    point_local_m=local, outward_local=event.outward_local,
                    start_tick=start_tick, peak_tick=start_tick+peak,
                    requested_ticks=ticks, ticks=len(force), impulse_ns=impulse,
                    spherical=spherical, direction_world=vector, force_world_n=force[peak],
                    peak=wrench[peak], wrench=wrench,
                ))
    return {key: np.asarray([r[key] for r in records]) for key in records[0]}
