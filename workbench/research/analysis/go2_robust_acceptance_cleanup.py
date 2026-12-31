"""Read-only reconciliation of a completed GPU1 run. No remote access.

acceptance/cleanup.json contains plan_hash, freeze_hash, checkpoint (the
candidate's relative path) and files (relative path -> SHA256). Include
manifest.json, progress.json, RESUME.md, checks/{cleanup-before.json,
cleanup-after.json,remote-final.sha256,preserved.sha256} and the applicable
copy lists below. progress.json has remote_job=null and checkpoints listing
retained paths (or {path,sha256} objects). No verdict is read from it.

Both snapshots contain at (ISO time with offset), gpu (UUID), remote and
local. Each scope has root, files, logical (sum of regular file lengths),
allocated (bytes). The before snapshot binds the inventories with
remote_sha256 and preserved_sha256. The after scopes must also say absent=true.
remote.root is manifest.remote. local.root is a dedicated relative scratch
directory, with explicit zero counts if unused. The remote scan excludes the
worker lock. Remote absence is a recorded observation, not a live check.

Use sha256sum syntax for both inventories, relative to each root. Retain
remote files under the same path, or map relocated duplicates in
checks/remote-final.copies.csv (source_path,preserved_path,sha256,bytes).
List local temporary copies in checks/preview-copies.csv
(preview_file,identical_sealed_input,sha256,logical,allocated). The two
local paths are relative to the run. Omit a CSV only if no copies apply.
"""
import csv
from datetime import datetime
from pathlib import Path
import re

from . import go2_robust_acceptance_registry as reg
from .go2_robust_acceptance_boot import GPU
from .go2_robust_acceptance_registry import Evidence, require


INDEX = 'acceptance/cleanup.json'
BEFORE = 'checks/cleanup-before.json'
AFTER = 'checks/cleanup-after.json'
REMOTE = 'checks/remote-final.sha256'
SAVED = 'checks/preserved.sha256'
COPIES = 'checks/remote-final.copies.csv'
TEMP = 'checks/preview-copies.csv'


def _relative(name):
    path = Path(name)
    require(path.parts and name == path.as_posix() and not path.is_absolute()
            and not {'..', 'private'}.intersection(path.parts), 'unsafe cleanup path '+name)
    return name


def _inventory(path):
    rows = {}
    for line in path.read_text().splitlines():
        sha, sep, text = line.partition('  ')
        name = _relative(text.removeprefix('./'))
        require(sep and reg.SHA256.fullmatch(sha) and name not in rows,
                'malformed or duplicate inventory entry '+name)
        rows[name] = sha
    require(rows, 'empty inventory '+path.name)
    return rows


def _copies(paths, which, saved):
    if which not in paths:
        return {}
    names = (['source_path', 'preserved_path', 'sha256', 'bytes'] if which == COPIES else
             ['preview_file', 'identical_sealed_input', 'sha256', 'logical', 'allocated'])
    copies = {}
    try:
        with paths[which].open(newline='') as stream:
            reader = csv.reader(stream, strict=True)
            require(next(reader, None) == names, 'copy inventory header')
            rows = list(reader)
    except csv.Error as exc:
        raise ValueError('malformed copy inventory') from exc
    for row in rows:
        require(len(row) == len(names), 'copy inventory columns')
        source, target, sha, size, *allocation = row
        source = _relative(source)
        require(source not in copies and source not in saved and target in saved
                and saved[target] == (sha, int(size)), 'unpreserved or duplicate copy '+source)
        amount = int(allocation[0]) if allocation else 0
        require(amount >= 0, 'negative copy allocation')
        copies[source] = target, amount
    require(copies, 'empty copy list '+which)
    return copies


def _totals(snapshot, scope):
    data = snapshot[scope]
    counts = tuple(data[key] for key in ('files', 'logical', 'allocated'))
    require(all(type(v) is int and v >= 0 for v in counts), 'bad byte counts '+scope)
    return counts


def _snapshots(root, paths, files):
    manifest, before, after = (reg.read(paths[name]) for name in ('manifest.json', BEFORE, AFTER))
    run = manifest['run']
    expected = '~/ws/newsim/diagnostics/go2-repair-'+run.removeprefix('go2-')
    require(run == root.name and re.fullmatch(r'go2-robust-[a-zA-Z0-9_-]+g1', run)
            and manifest['remote'] == expected and type(manifest['host_gpu']) is int and manifest['host_gpu'] == 1
            and manifest['gpu'] == before['gpu'] == after['gpu'] == GPU,
            'wrong run or GPU1 scope')
    start, end = (datetime.fromisoformat(shot['at']) for shot in (before, after))
    require(start.tzinfo and end.tzinfo and start < end and start >= datetime.fromisoformat(
            manifest['started']), 'invalid recovery timeline')
    require(before['remote_sha256'] == files[REMOTE] and before['preserved_sha256'] == files[SAVED],
            'inventories changed after the integrity check')
    local = _relative(before['local']['root'])
    for scope, name in [('remote', expected), ('local', local)]:
        require(before[scope]['root'] == after[scope]['root'] == name
                and _totals(after, scope) == (0, 0, 0) and after[scope]['absent'] is True,
                'unrecovered or changed scope '+scope)
    scratch = root/local
    require(not any(p.is_symlink() for p in (scratch, *scratch.parents)) and not scratch.exists(),
            'scratch still present or linked')
    return before, after


def _retained(ctx, receipt, saved, paths):
    checkpoint = receipt['checkpoint']
    require(receipt['plan_hash'] == ctx.plan_hash and receipt['freeze_hash'] == ctx.freeze_hash
            and ctx.freeze['policies']['candidate']['checkpoint'] == checkpoint,
            'wrong cleanup registration or checkpoint')
    progress = reg.read(paths['progress.json'])
    require(progress['remote_job'] is None and isinstance(progress['checkpoints'], list),
            'active job or absent resume state')
    retained = set()
    for item in progress['checkpoints']:
        name = item if isinstance(item, str) else item['path']
        require(name in saved and name not in retained and
                (isinstance(item, str) or saved[name][0] == item['sha256']), 'missing resume file')
        retained.add(name)
    require(checkpoint in retained, 'resume does not include candidate')
    for policy in ctx.freeze['policies'].values():
        name = policy['checkpoint']
        require(name in saved and saved[name][0] == ctx.freeze['files'][name],
                'lost or substituted frozen checkpoint '+name)
    require(ctx.scores, 'empty result registry')
    for row in ctx.scores.values():
        name = row['path']
        require(name in saved and saved[name][0] == row['sha256'], 'registered result not retained')
    return checkpoint


def cleanup(ctx) -> Evidence:
    """Missing, stale, partial or inconsistent evidence raises INCOMPLETE."""
    path = ctx.root/INDEX
    require(not path.is_symlink() and not path.parent.is_symlink() and path.is_file(),
            'missing cleanup manifest')
    files = {INDEX: reg.fingerprint(path)}
    receipt = reg.read(path)
    for name, sha in receipt['files'].items():
        require(name != INDEX, 'self-referential cleanup receipt')
        files[_relative(name)] = sha
    required = {'manifest.json', 'RESUME.md', 'progress.json', BEFORE, AFTER, SAVED, REMOTE}
    require(required <= files.keys(), 'missing cleanup proofs')
    paths = {name: reg.checked_path(ctx.root, name, sha) for name, sha in files.items()}
    before, after = _snapshots(ctx.root, paths, files)
    saved = {}
    for name, sha in _inventory(paths[SAVED]).items():
        size = reg.checked_path(ctx.root, name, sha).stat().st_size
        saved[name] = sha, size
    checkpoint = _retained(ctx, receipt, saved, paths)
    files[checkpoint] = saved[checkpoint][0]
    remote = _inventory(paths[REMOTE])
    digests = set(remote.values())
    require(files[checkpoint] in digests, 'unlinked GPU1 checkpoint')
    for row in ctx.scores.values():
        if '/results/' in row['path'] and row['path'].endswith('.npz'):
            require(row['sha256'] in digests, 'missing worker trace from GPU1 inventory')
    copies = _copies(paths, COPIES, saved)
    require(copies.keys() == remote.keys()-saved.keys(), 'missing or extraneous remote copy')
    logical = 0
    for source, sha in remote.items():
        target = copies[source][0] if source in copies else source
        expected, size = saved[target]
        require(sha == expected, 'remote inventory mismatch '+source)
        logical += size
    count, size, allocated = _totals(before, 'remote')
    require((count, size) == (len(remote), logical) and allocated > 0, 'incomplete remote inventory')
    local = _copies(paths, TEMP, saved)
    prefix = before['local']['root']+'/'
    require(all(name.startswith(prefix) for name in local), 'out-of-scope local file')
    totals = (len(local), sum(saved[name][1] for name, _ in local.values()),
              sum(amount for _, amount in local.values()))
    require(_totals(before, 'local') == totals, 'incomplete local inventory')
    return Evidence(True, files, dict(checkpoint=checkpoint, retained=len(saved),
                    remote_copies=len(copies), remote_before=before['remote'], local_before=before['local'],
                    remote_after=after['remote'], local_after=after['local'], checked_at=after['at'],
                    remote_allocated_reclaimed=allocated, local_allocated_reclaimed=totals[2]))
