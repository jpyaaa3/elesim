"""Audit the final comparison reel(s), without loading a submitted renderer.

acceptance/media.json is [{path, sha256, tracks:[{kind, id, role, sha256,
frame0, ticks}]}]. The outer hash binds a movie. Each track binds one scored
raw file (the installed evidence index for G auto). ticks lists the zero-based
100 Hz source row for *every* consecutive decoded frame starting at frame0.
Track times are local to the matched trial. Comparisons may share a movie or
be synchronized separate movies. Reels may have unscored titles and padding.

Kinds: success, worst (latest sustained Stand across E2, failures first),
rescued (previous C miss), terrain (E3), transfer (actual hybrid), auto (live).
The verification binds the submitted edit map to decoded PTS and hashed
physical records. It cannot establish pixel identity with a particular robot.
"""
from collections import defaultdict
import math
import subprocess

from . import go2_robust_acceptance_registry as reg
from .go2_robust_acceptance_boot import _file
from .go2_robust_acceptance_registry import Evidence, require


KINDS = {'success', 'worst', 'rescued', 'terrain', 'transfer', 'auto'}
# Seekable, self-contained demuxers only. Exclude playlists, concat, image
# sequences, virtual devices, network protocols and external media references.
FORMATS = ('mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,ogg,asf,mpeg,mpegts,'
           'flv,mxf,nut,dv,rm,wtv,ivf,hevc,h264,av1,mpegvideo,apng,gif')


def _probe(path):
    try:
        result = subprocess.run([
            '/usr/bin/ffprobe', '-v', 'error', '-protocol_whitelist', 'file',
            '-format_whitelist', FORMATS, '-select_streams', 'v:0', '-count_frames',
            '-show_frames', '-show_entries', 'stream=nb_read_frames,nb_frames,duration:'
            'frame=best_effort_timestamp_time,pkt_duration_time,duration_time:format=duration',
            '-of', 'json', '-i', str(path.absolute())], stdin=subprocess.DEVNULL,
            shell=False, capture_output=True, text=True, timeout=180)
    except subprocess.SubprocessError as exc:
        raise ValueError('ffprobe unavailable or timed out') from exc
    require(result.returncode == 0 and not result.stderr.strip(), 'video decode errors')
    data = reg.parse(result.stdout)
    stream, = data['streams']
    frames = data['frames']
    n = len(frames)
    require(n >= 2 and int(stream['nb_read_frames']) == n and
            (stream.get('nb_frames', 'N/A') == 'N/A' or int(stream['nb_frames']) == n),
            'incomplete decoded video')
    pts = [float(f['best_effort_timestamp_time']) for f in frames]
    require(all(math.isfinite(t) for t in pts) and all(a < b for a, b in zip(pts, pts[1:])),
            'invalid frame timestamps')
    end = frames[-1]
    last = next((float(end[k]) for k in ('duration_time', 'pkt_duration_time')
                 if end.get(k) not in (None, 'N/A') and float(end[k]) > 0), None)
    elapsed = pts[-1] - pts[0]
    duration = stream.get('duration')
    if duration in (None, 'N/A'):
        duration = elapsed + last if last is not None else data['format']['duration']
    duration = float(duration)
    require(math.isfinite(duration) and duration > elapsed and
            (last is None or abs(duration - elapsed - last) <= max(last, .001)),
            'unverifiable playback duration')
    return [t-pts[0] for t in pts] + [duration]


def _timing(track, clock, terminal):
    i, ticks = track['frame0'], track['ticks']
    require(type(i) is int and i >= 0 and isinstance(ticks, list) and len(ticks) >= 2
            and i+len(ticks) < len(clock) and ticks[0] == 0 and terminal > 0
            and all(type(k) is int and 0 <= k <= terminal for k in ticks)
            and all(a <= b for a, b in zip(ticks, ticks[1:])), 'invalid frame to tick map')
    end = i+len(ticks)
    duration = clock[end]-clock[i]
    errors = [abs(100*(t-clock[i])-k) for t, k in zip(clock[i:end], ticks)]
    # Allow a source-tick rounding error, plus the final displayed frame.
    tail = 100*(clock[end]-clock[end-1])
    ok = (max(errors) <= 1.001 and abs(100*duration-terminal) <= tail+1.001
          and terminal-ticks[-1] <= 100*(clock[end-1]-clock[end-2])+1.001)
    return dict(frame0=i, frames=len(ticks), seconds=duration, terminal=terminal,
                worst_error_ticks=max(errors), realtime=ok)


def _worst(ctx):
    rows = [ctx.scores[c['id'], 'candidate'] for c in ctx.plan['cases'] if c['split'] == 'E2']
    require(len(rows) == sum(reg.E['E2'].values()) and
            all(r['status'] == 'FAIL' or (r['status'] == 'PASS' and
                type(r['stable_tick']) is int and 1 <= r['stable_tick'] <= 121)
                for r in rows), 'unscored worst-case denominator')
    def rank(row):
        return row['status'] == 'FAIL', row.get('stable_tick') or 221
    worst = max(map(rank, rows))
    return {r['id'] for r in rows if rank(r) == worst}


def _coverage(kind, case, scores, worst, prior):
    role = set(scores)
    split, group = case['split'], case['group']
    row = scores['candidate']
    require(role <= set(case['roles']) and split != 'select' and
            all(len({r[k] for r in scores.values()}) == 1 for k in
                ('command_hash', 'environment_hash', 'initial_hash')), 'unmatched comparison')
    require(kind == 'worst' or row['status'] == 'PASS', 'not a successful candidate')
    if kind == 'success':
        require(len(role) >= 2, 'unpaired representative success')
    elif kind == 'worst':
        require(split == 'E2' and case['id'] in worst and role & {'D2', 'off'},
                'wrong worst E2 outcome or control')
    elif kind == 'rescued':
        old_split, original, success = prior[case['id']]
        require(split in reg.C and old_split == split and not success
                and reg.digest(case['condition']) == reg.digest(original)
                and (len(case['roles']) == 1 or role & {'D2', 'RFixed'}),
                'not a recovered historical case or missing registered control')
    elif kind == 'terrain':
        require(split == 'E3', 'not a held-out terrain trial')
    elif kind == 'transfer':
        h = scores['hybrid']
        n = len(case['condition']['edges'])
        require(split == 'G' and group in ('transfer', 'transfer_novel') and n in (2, 4)
                and h['status'] == 'PASS' and h['live'] == h['requests'] == n
                and h['first_mppi'] == n//2, 'missing actual two-way handover')
    elif kind == 'auto':
        require((split, group) == ('G', 'auto') and row['boot_id'] != scores['off']['boot_id']
                and row['views'] == 2 and row['pivot_request'] <= row['entry'] < row['turn_stop']
                and row['parked'] and row['hold'] and row['hold_s'] >= 5.,
                'missing installed paired task or pivot')


def _source(ctx, files, track, case):
    slot = case['id'], track['role']
    row = ctx.scores[slot]
    policy = ctx.freeze['policies'][slot[1]]
    require(row['status'] in ('PASS', 'FAIL') and row['ticks'] > 0
            and row['bundle'] == policy['id'] and track['sha256'] == row['sha256']
            and row['policy_sha256'] == ctx.freeze['files'][policy['checkpoint']],
            'unscored or substituted physical source')
    def bind(name, sha):
        require('private' not in name.split('/'), 'private source')
        source = reg.checked_path(ctx.root, name, sha)
        files[name] = sha
        return source
    path = bind(row['path'], row['sha256'])
    require(path == ctx.paths[slot], 'unbound source path')
    if case['group'] == 'auto':
        index = reg.read(path)
        require(index == row['sources'] and row['ticks'] == row['motion_ticks'], 'live trace index')
        for key in ('trace', 'report', 'telemetry', 'placement'):
            bind(index[key]['path'], index[key]['sha256'])
    return row


def media(ctx) -> Evidence:
    files, groups, videos, seen, sources = {}, defaultdict(dict), {}, set(), set()
    manifest = reg.read(_file(ctx, files, 'acceptance', 'media.json'))
    require(isinstance(manifest, list) and manifest, 'empty media manifest')
    roster = {c['id']: c for c in ctx.plan['cases']}
    for movie in manifest:
        name, sha = movie['path'], movie['sha256']
        require('private' not in name.split('/') and name not in videos and sha not in seen
                and isinstance(movie['tracks'], list) and movie['tracks'], 'duplicate or empty movie')
        videos[name] = reg.checked_path(ctx.root, name, sha)
        files[name] = sha
        seen.add(sha)
        for t in movie['tracks']:
            key, role = (t['kind'], t['id']), t['role']
            require(key[0] in KINDS and t['sha256'] not in sources and role not in groups[key],
                    'repeated or unknown source track')
            sources.add(t['sha256'])
            groups[key][role] = name, t, _source(ctx, files, t, roster[key[1]])
    require({kind for kind, _ in groups} == KINDS and seen.isdisjoint(sources), 'media coverage')
    worst = _worst(ctx)
    prior = reg.prior_cases(ctx.root.parent/'go2-repair-1215g1')
    for (kind, ident), roles in groups.items():
        _coverage(kind, roster[ident], {r: v[2] for r, v in roles.items()}, worst, prior)
    clocks = {name: _probe(path) for name, path in videos.items()}
    results, spans = [], defaultdict(list)
    for (kind, ident), roles in groups.items():
        starts = {}
        for role, (name, t, row) in roles.items():
            terminal = row['ticks'] - int(roster[ident]['group'] == 'auto')
            timing = _timing(t, clocks[name], terminal)
            if kind == 'transfer' and role == 'hybrid':
                edges = roster[ident]['condition']['edges']
                require(all(any(a <= t0 < b for t0 in t['ticks'])
                            for a, b in zip(edges, [*edges[1:], terminal+1])),
                        'transfer skipped in frame map')
            if kind == 'auto' and role == 'candidate':
                require(any(row['entry'] <= t0 < row['turn_stop'] for t0 in t['ticks']),
                        'pivot skipped in frame map')
            first = t['frame0']
            require(starts.setdefault(name, first) == first, 'unaligned comparison panels')
            spans[name].append((first, first+timing['frames'], ident))
            results.append(dict(kind=kind, id=ident, role=role, path=name, raw=row['path'], **timing))
    for runs in spans.values():
        for i, (start, end, ident) in enumerate(runs):
            require(all(ident == other or b <= start or end <= a for a, b, other in runs[:i]),
                    'same frames assigned to unrelated cases')
    return Evidence(all(r['realtime'] for r in results), files,
                    dict(tracks=results, worst_ids=sorted(worst), prior_pairs=reg.PRIOR_PAIRS,
                         videos={n: dict(frames=len(c)-1, seconds=c[-1]) for n, c in clocks.items()}))
