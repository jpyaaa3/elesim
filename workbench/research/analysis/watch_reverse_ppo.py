"""Keep checkpoint videos and final Home evaluation running on the GPU host."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def watch(root, pid):
    root = root.resolve()
    report = dict(training_pid=pid, training_root=str(root), events=[], status='monitoring')

    def save():
        path = root/'video-watch.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2))
        os.replace(temporary, path)

    def run(label, command):
        with (root/f'{label}.log').open('xb') as log:
            result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, check=False)
        report['events'].append(dict(label=label, returncode=result.returncode, command=command))
        save()

    save()
    recorded = set()
    while True:
        completion = root/'training/completion.json'
        finished = json.loads(completion.read_text()) if completion.exists() else None
        try:
            command = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
            alive = ('workbench.research.experiments.hug_reverse_rl.experiment' in command
                     and str(root/'training') in command)
        except FileNotFoundError:
            alive = False
        if not alive and finished is None:
            report['status'] = 'training-process-missing'
            save()
            return 1
        labels = [f'model_{i}' for i in (100, 500, 1000, 1500)]
        if finished and finished.get('status') == 'training_budget_finished':
            labels.append('model_final')
        for label in labels:
            checkpoint = root/'training'/f'{label}.pt'
            if label in recorded or not Path(str(checkpoint)+'.curriculum.json').is_file():
                continue
            recorded.add(label)
            run(f'video-{label}', [sys.executable, '-u', '-m',
                'workbench.research.analysis.record_reverse_ppo', '--plan', str(root/'plan'),
                '--checkpoint', str(checkpoint), '--output', str(root/'reports'/label)])
        if finished:
            if finished.get('status') == 'training_budget_finished':
                run('evaluation-final', [sys.executable, '-u', '-m',
                    'workbench.research.experiments.hug_reverse_rl.experiment', 'evaluate',
                    '--plan', str(root/'plan'), '--policy', str(root/'training/policy.npz'),
                    '--output', str(root/'evaluation-final'), '--start', 'nominal-home',
                    '--repetitions', '3', '--video'])
            report['status'] = 'training-ended'
            report['training_completion'] = finished
            save()
            return 0
        time.sleep(60)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pid', type=int, required=True)
    args = parser.parse_args(argv)
    return watch(args.root, args.pid)


if __name__ == '__main__':
    raise SystemExit(main())
