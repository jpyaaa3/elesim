"""Quarantine repeatable input failures before dispatch, under the lane lock."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import time


def load(root):
    path = root/'workbench/research/support/go2_gen2_deadline_supervisor.py'
    spec = importlib.util.spec_from_file_location('supervisor', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inspect(q, root, gpu, names, strikes):
    invalid = {}
    for name in names:
        folder = root/name
        if (folder/'intent.json').exists() or (folder/'result.json').exists():
            continue
        job = q.read(folder/'job.json')
        if job['gpu'] != gpu or job['kit'] != name or job['uuid'] != q.GPU[gpu]:
            raise ValueError(name)
        try:
            q.check(root.parent/name, 'files.sha256', job['pin'])
        except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as exc:
            invalid[name] = (q.pin(folder/'job.json'), str(exc))
    for name, problem in invalid.items():
        if strikes.get(name) != problem:
            continue
        with q.lock(root/f'running{gpu}.lock') as fd:
            folder = root/name
            if fd is None or (folder/'intent.json').exists() or (folder/'result.json').exists():
                continue
            if q.pin(folder/'job.json') != problem[0]:
                continue
            job = q.read(folder/'job.json')
            try:
                q.check(root.parent/name, 'files.sha256', job['pin'])
            except (ValueError, FileNotFoundError, subprocess.CalledProcessError):
                q.save(folder/'result.json', dict(state='failed', code=126, finished=q.when(),
                    request=problem[0], error=problem[1], phase='input'), once=True)
                print(q.when(), 'quarantined', name, flush=True)
    return invalid


def sweep(q, root, strikes, now):
    """Discover later registrations too. One unreadable record cannot hide peers."""
    pending, errors, invalid, counts = {}, {}, {}, {}
    for path in sorted(root.glob("v2-*/job.json")):
        name = path.parent.name
        if (path.parent/"result.json").exists():
            continue
        try:
            job = q.read(path)
            gpu = job["gpu"]
            if (not q.LABEL.fullmatch(name) or path.is_symlink() or path.parent.is_symlink()
                    or job["kit"] != name or job["uuid"] != q.GPU[gpu]):
                raise ValueError("registration mismatch")
            if now >= q.LIMIT[gpu] or q.stopped(root, gpu):
                continue
            state = "active" if (path.parent/"intent.json").exists() else q.eligible(root, job)
            if state == "ready":
                invalid.update(inspect(q, root, gpu, [name], strikes))
                if (path.parent/"result.json").exists():
                    state = "quarantined"
                elif name in invalid:
                    state = "input_error"
            pending[name] = state
            counts.setdefault(gpu, {}).setdefault(state, 0)
            counts[gpu][state] += 1
        except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            errors[name] = repr(exc)
    return dict(time=q.when(), pending=pending, counts=counts, errors=errors, strikes=invalid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    q = load(root)
    strikes = {}
    while time.time() < q.LIMIT[1] and not (root/"DONE").exists():
        report = sweep(q, root, strikes, time.time())
        q.save(Path("queue-health.json"), report)
        strikes = report["strikes"]
        time.sleep(2 if strikes else 20)


if __name__ == '__main__':
    main()
