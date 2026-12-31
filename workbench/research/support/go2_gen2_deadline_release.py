"""One-shot GPU2 closeout, independent of the SSH session and tmux lane."""
import argparse
from pathlib import Path
import time

from . import go2_gen2_deadline_supervisor as supervisor


def inspect(root, *, release=False):
    """Only a registered intent for this lane can own an eligible Sim container."""
    if release:
        now = time.time()
        if not supervisor.LIMIT[2] <= now < supervisor.LIMIT[2] + 30*60:
            raise ValueError("outside one-time closeout window")
        (root/"STOP2").touch(exist_ok=True)
    supervisor.verify_gpu(2)
    record = dict(time=supervisor.when(), uuid=supervisor.GPU[2], release=release,
                  active={}, errors={})
    for path in sorted(root.glob("v2-*/intent.json")):
        try:
            folder = path.parent
            request = folder/"job.json"
            job = supervisor.read(request)
            if job["gpu"] != 2:
                continue
            if (job["uuid"] != record["uuid"] or job["kit"] != folder.name
                    or supervisor.read(path)["request"] != supervisor.pin(request)
                    or any(not supervisor.LABEL.fullmatch(x) for x in job["trials"])):
                raise ValueError("changed request")
            found = supervisor.resources(root, job, stop=release)
            if found:
                record["active"][job["kit"]] = found
        except Exception as exc:
            record["errors"][path.parent.name] = str(exc)
    return record


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--release", action="store_true")
    args = cli.parse_args()
    root = args.root.resolve(strict=True)
    if root.name != "v2-deadline968":
        raise ValueError("wrong scheduler")
    before = inspect(root, release=args.release)
    if not args.release:
        print(before, flush=True)
        return
    after = inspect(root)
    report = dict(before=before, after=after)
    supervisor.save(root/f"release2-{time.time_ns()}.json", report, once=True)
    print(report, flush=True)
    if after["active"] or after["errors"] or before["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
