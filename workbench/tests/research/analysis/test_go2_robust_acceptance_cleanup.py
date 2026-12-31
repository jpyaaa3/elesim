"""Synthetic manifests only. This module never removes or contacts anything."""
import json
from types import SimpleNamespace

import pytest

from workbench.research.analysis import go2_robust_acceptance_cleanup as audit
from workbench.research.analysis import go2_robust_acceptance_registry as reg


WEIGHTS = 'weights/actor.npz'
RESULT = 'job/results/motion.npz'
RUN = 'go2-robust-1216g1'
SCOPE = '~/ws/newsim/diagnostics/go2-repair-robust-1216g1'


def _write(root, name, value):
    path = root/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))
    return reg.fingerprint(path)


def _fixture(folder, *, copies=True, change=lambda data: None):
    root = folder/RUN
    weight = _write(root, WEIGHTS, 'frozen')
    raw = _write(root, RESULT, 'motion')
    files = {WEIGHTS: weight, RESULT: raw}
    policy = dict(checkpoint=WEIGHTS)
    ctx = SimpleNamespace(root=root, plan_hash='1'*64, freeze_hash='2'*64,
                          freeze=dict(files={WEIGHTS: weight}, policies={'candidate': policy}),
                          scores={('motion', 'candidate'): dict(path=RESULT, sha256=raw)})
    empty = dict(files=0, logical=0, allocated=0)
    before = dict(at='2026-12-16T18:25:32+09:00', gpu=audit.GPU,
                  remote=dict(root=SCOPE, files=2, logical=12, allocated=16384),
                  local=dict(root='scratch', **empty))
    after = dict(at='2026-12-16T18:25:33+09:00', gpu=audit.GPU,
                 remote=dict(root=SCOPE, absent=True, **empty), local=dict(root='scratch', absent=True, **empty))
    data = {
        'manifest.json': dict(run=RUN, host_gpu=1, remote=SCOPE, gpu=audit.GPU,
                              started='2026-12-16T11:00:00+09:00'),
        'progress.json': dict(remote_job=None, checkpoints=[dict(path=WEIGHTS, sha256=weight)]),
        'RESUME.md': 'Retained actor at '+WEIGHTS,
        audit.BEFORE: before, audit.AFTER: after,
        audit.SAVED: ''.join(f'{sha}  {name}\n' for name, sha in files.items()),
        audit.REMOTE: ''.join(f'{sha}  ./{name}\n' for name, sha in files.items()),
    }
    if copies:
        before['remote'].update(files=3, logical=18)
        before['local'].update(files=1, logical=6, allocated=4096)
        data[audit.REMOTE] += f'{weight}  ./job/plans/actor.npz\n'
        data[audit.COPIES] = ('source_path,preserved_path,sha256,bytes\n'
                              f'job/plans/actor.npz,{WEIGHTS},{weight},6\n')
        data[audit.TEMP] = ('preview_file,identical_sealed_input,sha256,logical,allocated\n'
                            f'scratch/actor.npz,{WEIGHTS},{weight},6,4096\n')
    change(data)
    for name, field in [(audit.REMOTE, 'remote_sha256'), (audit.SAVED, 'preserved_sha256')]:
        before.setdefault(field, _write(root, name, data[name]))
    sums = {name: _write(root, name, value) for name, value in data.items()}
    _write(root, audit.INDEX, dict(plan_hash=ctx.plan_hash, freeze_hash=ctx.freeze_hash,
                                  checkpoint=WEIGHTS, files=sums))
    return ctx


@pytest.mark.parametrize('copies', [True, False])
def test_reconciles_exact_content_and_explicit_empty_local_scope(tmp_path, copies):
    ctx = _fixture(tmp_path, copies=copies)
    ev = audit.cleanup(ctx)
    assert ev.passed and ev.files[WEIGHTS] == ctx.freeze['files'][WEIGHTS]
    assert ev.measurements['remote_allocated_reclaimed'] == 16384
    assert ev.measurements['local_allocated_reclaimed'] == (4096 if copies else 0)
    assert ev.measurements['remote_copies'] == int(copies)
    for path, sha in ev.files.items():
        reg.checked_path(ctx.root, path, sha)
    reg.digest(ev.measurements)


@pytest.mark.parametrize('attack', [
    'remote_count', 'local_bytes', 'local_space', 'zero_allocation', 'negative', 'gpu',
    'wrong_root', 'remote_absent', 'local_absent', 'remaining', 'clock', 'active', 'no_resume',
    'stale_weight', 'empty_manifest', 'duplicate', 'traversal', 'local_path', 'copy_size',
    'false_alias', 'duplicate_copy', 'missing_copy', 'stale_bind', 'stale_local', 'changed_output',
])
def test_recomputed_receipt_is_not_sufficient(tmp_path, attack):
    def edit(d):
        b, a = d[audit.BEFORE], d[audit.AFTER]
        if attack == 'remote_count':
            b['remote']['files'] -= 1
        elif attack == 'local_bytes':
            b['local']['logical'] = 7
        elif attack == 'local_space':
            b['local']['allocated'] += 4096
        elif attack == 'zero_allocation':
            b['remote']['allocated'] = 0
        elif attack == 'negative':
            b['remote']['allocated'] = -1
        elif attack == 'gpu':
            b['gpu'] = 'GPU0'
        elif attack == 'wrong_root':
            a['remote']['root'] = b['remote']['root'] = d['manifest.json']['remote'] = '~/ws/newsim'
        elif attack == 'remote_absent':
            a['remote']['absent'] = False
        elif attack == 'local_absent':
            a['local']['absent'] = False
        elif attack == 'remaining':
            a['remote']['files'] = 1
        elif attack == 'clock':
            b['at'] = a['at']
        elif attack == 'active':
            d['progress.json']['remote_job'] = 'still-running'
        elif attack == 'no_resume':
            d['progress.json']['checkpoints'] = []
        elif attack == 'stale_weight':
            d['progress.json']['checkpoints'][0]['sha256'] = 'f'*64
        elif attack == 'empty_manifest':
            d[audit.REMOTE] = ''
        elif attack == 'duplicate':
            d[audit.SAVED] += d[audit.SAVED]
        elif attack == 'traversal':
            d[audit.REMOTE] = d[audit.REMOTE].replace('./job/', '../job/')
        elif attack == 'local_path':
            d[audit.TEMP] = d[audit.TEMP].replace('scratch/', 'different/')
        elif attack == 'copy_size':
            d[audit.COPIES] = d[audit.COPIES].replace(',6\n', ',7\n')
        elif attack == 'false_alias':
            d[audit.COPIES] = d[audit.COPIES].replace(WEIGHTS, RESULT)
        elif attack == 'duplicate_copy':
            d[audit.TEMP] += d[audit.TEMP].splitlines(keepends=True)[1]
        elif attack == 'missing_copy':
            del d[audit.COPIES]
        elif attack == 'stale_bind':
            b['remote_sha256'] = 'b'*64
        elif attack == 'stale_local':
            b['preserved_sha256'] = 'b'*64
        else:
            d[audit.REMOTE] = d[audit.REMOTE].replace(d[audit.SAVED].splitlines()[1][:64], 'f'*64)
    with pytest.raises(ValueError):
        audit.cleanup(_fixture(tmp_path, change=edit))


@pytest.mark.parametrize('change', ['remaining', 'symlink', 'weight', 'trace', 'record', 'freeze', 'plan'])
def test_rechecks_current_local_files_and_registration(tmp_path, change):
    ctx = _fixture(tmp_path)
    if change == 'remaining':
        _write(ctx.root, 'scratch/leftover', 'unexpected')
    elif change == 'symlink':
        (ctx.root/'scratch').symlink_to(ctx.root/'gone')
    elif change == 'weight':
        _write(ctx.root, WEIGHTS, 'edited')
    elif change == 'trace':
        _write(ctx.root, RESULT, 'edited')
    elif change == 'record':
        ctx.scores['motion', 'candidate']['sha256'] = 'a'*64
    elif change == 'freeze':
        ctx.freeze_hash = 'a'*64
    else:
        ctx.plan_hash = 'a'*64
    with pytest.raises(ValueError):
        audit.cleanup(ctx)
