"""Render solved wide-study lanes with the Genesis pose clock and terminal verdict.

Run from the repository root with STUDY [video-50 video-75 ...] --sheet.
The default includes every in/video-*.json lane. Explicit keys also accept
wide_probe development traces. Neither sampling nor the sheet selects by result.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from . import video, wide_measurements
from .geometry import POLICY
from .wide_geometry import digest, read, save

FPS = 25
NAVY, WHITE, GREY = (53, 35, 20), (250, 252, 251), (198, 185, 165)
MINT, AMBER = (195, 224, 80), (111, 179, 255)


def _probe(src, report, lane):
    """Read a 100 Hz fixed-base wide_probe log, retaining only the solved prefix."""
    row = report['rows'][lane]
    end = row['tick']
    samples = src['samples'][lane, :end+1]
    if (not np.array_equal(src['last_ticks'], [r['tick'] for r in report['rows']])
            or samples.shape != (end+1, 22) or report['free']
            or not np.allclose(samples[-1, :7], row['final_xyz_m'] + row['final_quat_wxyz'], atol=1e-6)
            or not np.isclose(samples[-1, 14]*.01, row['hold_s'])):
        raise ValueError('Inconsistent dense terminal sample')
    ticks = np.arange(0, end+1, 4)
    links = src['links'].tolist()
    poses = np.concatenate((src['poses'][lane, ticks], samples[ticks, None, :7]), axis=1)
    if (poses.shape != (len(ticks), len(links)+1, 7) or not np.isfinite(poses).all()
            or not np.isfinite(samples).all() or len(set(links)) != len(links)
            or not np.allclose(np.linalg.norm(poses[..., 3:], axis=2), 1., atol=1e-4)):
        raise ValueError('Invalid dense poses')
    transforms = np.tile(np.eye(4), (*poses.shape[:2], 1, 1))
    transforms[..., :3, 3] = poses[..., :3]
    rot = Rotation.from_quat(poses[..., [4, 5, 6, 3]].reshape(-1, 4))
    transforms[..., :3, :3] = rot.as_matrix().reshape(*poses.shape[:2], 3, 3)
    return video.Replay(lane, links, ticks, .01, report['diameter_mm'], transforms,
                        samples[ticks, 13], samples[ticks, 14]*.01, samples[ticks, 8:10].astype(bool),
                        row, False)


def cases(root, key, lane=None):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', key):
        raise ValueError('Expected a batch key')
    name = key.removeprefix('free-').removeprefix('off-')
    source = root / 'in' / f'{name}.npz'
    index = source.with_suffix('.json')
    report = root / 'out' / f'{key}.json'
    traces = [p for p in (report.with_suffix('.npz'), report.with_name(f'{key}-trace.npz')) if p.exists()]
    if len(traces) != 1:
        raise ValueError(f'Expected exactly one pose trace for {key}')
    trace, = traces
    info, plan = read(report), read(index)
    rows, d = info['rows'], info['diameter_mm']
    if (not rows or not 50 <= d <= 250 or info['urdf_sha256'] != digest(video.URDF)
            or info['policy_sha256'] != digest(POLICY / 'manifest.json')
            or info['settings']['dt'] != .01 or info['settings']['hold_duration_s'] != 5.
            or info['legacy_mass'] or not np.isclose(info['mass_kg'], .3, atol=1e-5)
            or info['input_sha256'] != plan['input_sha256'] or digest(source) != info['input_sha256']
            or plan['diameter_mm'] != d or (lane is not None and not 0 <= lane < len(rows))):
        raise ValueError(f'Unexpected physics, input or lane in {key}')
    dense = 'schema' not in info
    if dense:
        plans = {p['lane']: p for p in plan['rows']}
        if len(plans) != len(plan['rows']) or set(plans) != set(range(len(rows))):
            raise ValueError('Missing or repeated development lane')
    else:
        plans = {p['lane']: p for p, r in wide_measurements.bindings(root, key) if r is not None}
    hashes = dict(input=info['input_sha256'], index=digest(index), report=digest(report),
                  trace=digest(trace), urdf=info['urdf_sha256'], policy=info['policy_sha256'],
                  renderer=digest(Path(video.__file__)), annotations=digest(Path(__file__)))
    with np.load(source, allow_pickle=False) as batch, np.load(trace, allow_pickle=False) as src:
        expected = np.arange(0, max(r['tick'] for r in rows)+1, 1 if dense else 4)
        if (batch['diameter_mm'].item() != d or batch['commands'].shape != (len(rows), 2001, 4)
                or not np.array_equal(src['ticks'], expected)
                or not np.array_equal(src['commands'], batch['commands'][:, expected])):
            raise ValueError(f'Pose clock or command history mismatch in {key}')
        for i in range(len(rows)) if lane is None else [lane]:
            p, r = plans[i], rows[i]
            if (r['index'] != i or r['diameter_mm'] != d or r['xy_mm'] != p['xy_mm']
                    or r['xy_mm'] != batch['xy_mm'][i].tolist() or not 0 <= r['tick'] <= 2000
                    or not np.isclose(r['duration_s'], (r['tick']+1)*.01)
                    or r['success'] != (r['reason'] == 'success')):
                raise ValueError(f'Mismatched replay {key} lane {i}')
            replay = _probe(src, info, i) if dense else video.Replay.load(trace, report, i)
            reason = wide_measurements.strict_reason(r)
            meta = dict(schema='hug-wide-video-v1', key=key, lane=i, diameter_mm=d, plan=p,
                        source='wide_probe' if dense else 'physics', sha256=hashes, trace=trace.name,
                        seed=info['seed'], free=replay.free, stance=info.get('stance'), result=r,
                        success=reason == 'success', reason=reason, fps=FPS, frames=len(replay.ticks),
                        first_tick=0, last_tick=int(replay.ticks[-1]), stride=4, dt_s=replay.dt,
                        sample_time='(tick + 1) * dt_s', terminal_offset_s=(r['tick']%4)*replay.dt)
            yield replay, meta


def verdict(meta):
    """Use reported terminal flags and extrema, never infer cause from the pose."""
    reason, r = meta['reason'], meta['result']
    if reason == 'success':
        return f"Held {r['hold_s']:.2f} s   /   slip {r['slip_mm']:.1f} mm"
    if r['fault_links']:
        return 'Contact   /   ' + ' + '.join(s.replace('_', ' ') for s in r['fault_links'])
    if r['joint_fault']:
        return 'Joint check   /   ' + ', '.join(k for k, v in r['joint_fault_flags'].items() if v)
    if reason == 'tracking_error' or any(r['tracking_fault']):
        axes = ('linear', 'roll', 'bend 1', 'bend 2')
        return 'Tracking error   /   ' + ', '.join(k for k, v in zip(axes, r['tracking_fault']) if v)
    if reason == 'timeout':
        if not r['grasp']:
            return 'Timeout   /   no confirmed grasp'
        if not r['lift']:
            return 'Timeout   /   no confirmed lift'
        return f"Timeout   /   best hold {r['best_hold_s']:.2f} s"
    return {'deadline': 'Over 20 s', 'post_grasp_unverified': 'Under 5 s after grasp',
            'terminal_gate': 'Terminal checks failed'}.get(reason, reason.replace('_', ' ').capitalize())


def _label(frame, value, x, y, width, size=.55, color=WHITE, weight=1):
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    measured = cv2.getTextSize(value, font, size, weight)[0][0]
    cv2.putText(frame, value, (x, y), font, size*min(1., width/max(1, measured)), color, weight, cv2.LINE_AA)


def draw(renderer, meta, i):
    import cv2

    r, p = meta['result'], meta['plan']
    replay = renderer.replay
    frame = renderer.frame(i, '')
    frame[:video.TOP] = frame[video.TOP + video.IMAGE_H:] = NAVY
    _label(frame, f'{replay.diameter:g} mm', 22, 43, 140, .96, MINT, 2)
    split = 'Development' if meta['source'] == 'wide_probe' else p['split'].capitalize()
    _label(frame, f"{split}   /   point {p['point']}   /   lane {replay.lane}", 184, 25, 382)
    _label(frame, f"XY  ({p['xy_mm'][0]:.1f}, {p['xy_mm'][1]:.1f}) mm", 184, 49, 382, .51, GREY)
    base = 'Fixed base' if not replay.free else 'Free base' + (' + stance' if meta['stance'] else '')
    _label(frame, f"Genesis   /   {base}   /   1x", 592, 25, 308)
    _label(frame, p['method'], 592, 49, 308, .51, GREY)
    status, accent = ('PASS', MINT) if meta['success'] else ('FAIL', AMBER)
    _label(frame, f"{status}   /   final at {r['duration_s']:.2f} s", 926, 25, 332, .58, accent, 2)
    _label(frame, verdict(meta), 926, 49, 332, .54)

    tick = int(replay.ticks[i])
    time = (tick+1)*replay.dt
    grip = r['grasp_tick']
    hold = 0. if grip is None else min(replay.hold[i], max(0, tick-grip+1)*replay.dt)
    mm = round(float(replay.clearance[i])*1000, 1) or 0.
    for x, name, value in [(22, 'Simulation time', f'{time:.2f} s'),
                           (230, 'Floor clearance', f'{mm:.1f} mm'),
                           (463, 'Hold since grasp', f'{hold:.2f} / 5 s')]:
        _label(frame, name, x, 650, 203, .55, GREY)
        _label(frame, value, x, 691, 203, .82, WHITE, 2)
    frame[704:709, 463:667] = (95, 75, 60)
    frame[704:709, 463:463+round(204*min(1., hold/5))] = MINT
    for j, contact in enumerate(('Proximal', 'Distal')):
        y = 654+33*j
        hit = replay.touch[i, j]
        cv2.circle(frame, (735, y-5), 7, MINT if hit else GREY, -1 if hit else 1, cv2.LINE_AA)
        _label(frame, contact+' contact', 754, y, 170, .54, WHITE if hit else GREY)
    _label(frame, 'Grasp confirmed' if grip is not None and tick >= grip else 'Grasp unconfirmed',
           975, 654, 265, .58, MINT if grip is not None and tick >= grip else GREY)
    if r['would_abort'] and tick >= r['body_stop_tick']:
        _label(frame, 'Base stop threshold crossed', 975, 687, 278, .55, AMBER)
    else:
        _label(frame, 'Clearance gate   /   20 mm', 975, 687, 278, .54, GREY)
    return frame


def _encode(renderer, meta, path):
    command = ['ffmpeg', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
               '-s', f'{video.WIDTH}x{video.HEIGHT}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
               '-threads', '3', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i in range(meta['frames']):
            encoder.stdin.write(draw(renderer, meta, i).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('ffmpeg encoding failed')
    probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                     '-show_entries', 'stream=width,height,nb_frames,avg_frame_rate',
                                     '-of', 'json', str(path)])
    stream, = json.loads(probe)['streams']
    if (stream['width'] != video.WIDTH or stream['height'] != video.HEIGHT
            or int(stream['nb_frames']) != meta['frames'] or stream['avg_frame_rate'] != f'{FPS}/1'):
        raise RuntimeError('Frame count, dimensions or clock changed during encoding')


def _render(replay, meta, movie, renderer):
    sidecar = movie.with_suffix('.json')
    if movie.exists() or sidecar.exists():
        if movie.is_file() and sidecar.is_file() and read(sidecar) == dict(meta, mp4_sha256=digest(movie)):
            return renderer
        raise FileExistsError(f'Conflicting media for {movie}')
    if renderer is None:
        renderer = video.Renderer(replay)
    else:
        # One software EGL surface for the entire study. Only the object size
        # and camera fit change between diameters of the same assembly.
        if renderer.replay.links != replay.links:
            raise ValueError('Changed assembly link order')
        if renderer.replay.diameter != replay.diameter:
            idx, ident, origin, shade = renderer.objects[-1]
            renderer.gl.glDeleteLists(ident, 1)
            renderer.objects[-1] = idx, video._cylinder(renderer.gl, replay.diameter), origin, shade
        renderer.replay = replay
        renderer.world = video.overview(replay)
    with TemporaryDirectory(dir=movie.parent, prefix='encode-') as work:
        tmp = Path(work) / movie.name
        _encode(renderer, meta, tmp)
        movie.hardlink_to(tmp)
        save(sidecar, dict(meta, mp4_sha256=digest(movie)))
    return renderer


def overview(clips, path):
    """Show each video's last recorded pose with its independent final result."""
    import cv2

    cols = min(3, len(clips))
    rows = (len(clips)+cols-1)//cols
    sheet = np.full((rows*318+84, cols*560+18, 3), NAVY, np.uint8)
    _label(sheet, 'Cylinder wrap   /   Genesis replays', 18, 33, sheet.shape[1]-36, .81, WHITE, 2)
    _label(sheet, 'Last sampled poses at 25 fps. Verdict times use the 100 Hz simulation clock.',
           18, 58, sheet.shape[1]-36, .54, GREY)
    for i, (movie, meta) in enumerate(sorted(clips, key=lambda item: (item[1]['diameter_mm'], item[1]['lane']))):
        # Decode the actual clip so a stale preview cannot enter the sheet.
        data = subprocess.check_output(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(movie),
                                        '-vf', f"select=eq(n\\,{meta['frames']-1})", '-frames:v', '1',
                                        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-threads', '1', '-'])
        frame = np.frombuffer(data, np.uint8).reshape(video.HEIGHT, video.WIDTH, 3)
        x, y = 18+(i%cols)*560, 82+(i//cols)*318
        h, w = 236, 542
        raw = frame[video.TOP:video.TOP+video.IMAGE_H]
        sheet[y:y+h, x:x+w] = cv2.resize(raw, (w, h), interpolation=cv2.INTER_AREA)
        status, color = ('PASS', MINT) if meta['success'] else ('FAIL', AMBER)
        _label(sheet, f"{meta['diameter_mm']:g} mm   /   {status}", x, y+h+26, 210, .65, color, 2)
        _label(sheet, f"point {meta['plan']['point']}   /   lane {meta['lane']}   /   {meta['result']['duration_s']:.2f} s",
               x+244, y+h+26, 292, .53, GREY)
        _label(sheet, verdict(meta), x, y+h+52, w-4, .57)
    ok, data = cv2.imencode('.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError('Overview encoding failed')
    if path.is_file() and path.read_bytes() == data.tobytes():
        return
    with path.open('xb') as stream:
        stream.write(data)


def run(root, keys=(), *, output=None, lane=None, sheet=False):
    import cv2

    cv2.setNumThreads(1)
    output = output or root / 'media'
    keys = keys or [path.stem for path in sorted((root / 'in').glob('video-*.json'))]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError('Expected one or more distinct video batches')
    output.mkdir(parents=True, exist_ok=True)
    renderer, clips = None, []
    for key in keys:
        for replay, meta in cases(root, key, lane):
            movie = output / f'{key}-lane{replay.lane}.mp4'
            renderer = _render(replay, meta, movie, renderer)
            print(movie, meta['frames'], 'frames', meta['reason'], flush=True)
            clips.append((movie, meta))
    if sheet:
        overview(clips, output / 'overview.jpg')
    return [path for path, _ in clips]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('keys', nargs='*')
    parser.add_argument('--output', type=Path, help='Defaults to STUDY/media')
    parser.add_argument('--lane', type=int, help='Select a single lane from each key')
    parser.add_argument('--sheet', action='store_true', help='Write overview.jpg from the encoded clips')
    run(**vars(parser.parse_args()))
