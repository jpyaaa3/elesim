"""Evaluate immutable Hugmap holdouts and select a policy using validation only.

Multiple --checkpoint arguments are permitted for validation. Test accepts one
previously chosen checkpoint. Every candidate starts at Home by default.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from .configs.loader import load_config
from .eval import evaluate_condition
from .envs.wrap_env import WrapGraspEnv
from .train import build_runner, resolve_checkpoint, set_seed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, action="append")
    parser.add_argument("--overlay", default=[], action="append")
    parser.add_argument("--set", default=[], action="append", dest="overrides")
    parser.add_argument("--partition", choices=("validation", "test"), default="validation")
    parser.add_argument("--start-at", choices=("home", "goal"), default="home")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.episodes < 1 or (args.partition == "test" and len(args.checkpoint) != 1):
        parser.error("episodes must be positive; test evaluates one chosen checkpoint")
    paths = [resolve_checkpoint(p) for p in args.checkpoint]
    cfg = load_config(overlays=args.overlay, overrides=[*args.overrides,
        f"start_pose.hugmap.partition={args.partition}"])
    if not cfg.start_pose.hugmap.enable or not cfg.start_pose.hugmap.dataset_path:
        parser.error("a Hugmap representative dataset is required")
    # Check provenance before spending time on a Genesis build.
    from .hugmap import HugmapGoals
    from .scene import resolve_bundle_dir
    bank = HugmapGoals(cfg.resolved_for_curriculum(), resolve_bundle_dir(cfg), "cpu")
    for path in paths:
        saved = path.parent / "goal_split.json"
        if not saved.is_file() or json.loads(saved.read_text())["sha256"] != bank.manifest["sha256"]:
            raise SystemExit(f"Checkpoint split provenance differs or is missing: {path}")
    set_seed(cfg.runtime.seed)
    env = WrapGraspEnv(cfg)
    env.freeze_start_pose_at_home()
    if args.start_at == "goal":
        env._start_t_lo = env._start_t_hi = 1.0
    report = dict(partition=args.partition, start_at=args.start_at,
                  split_sha256=env.hugmap.manifest["sha256"],
                  scope="physical wrap-and-lift; static candidate is not a success label",
                  metadata=env.metadata(),
                  checkpoints=[])
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"Refusing to overwrite evaluation evidence: {out}")
    with tempfile.TemporaryDirectory(prefix="elesim-goal-eval-") as directory:
        runner = build_runner(env, cfg, Path(directory))
        for path in paths:
            env._generator.manual_seed(cfg.runtime.seed)
            runner.load(str(path), map_location=str(env.device))
            policy = runner.get_inference_policy(device=env.device)
            results = []
            for index, candidate in enumerate(env.hugmap.conditions):
                with torch.inference_mode():
                    result = evaluate_condition(env, policy, dx_m=0, dy_m=0, yaw_rad=0,
                        radius_m=candidate["row"][0]/2000, episodes=args.episodes,
                        candidate_index=index)
                results.append(result)
                print(f"[goal-eval] {args.partition} {path.name} "
                      f"{index+1}/{len(env.hugmap.conditions)} "
                      f"{candidate['id']} success={result.success_rate:.1%} "
                      f"failures={result.failures}", flush=True)
            report["checkpoints"].append(dict(
                checkpoint=str(path),
                macro_success_rate=sum(r.success_rate for r in results)/len(results),
                episodes=sum(r.episodes for r in results),
                successes=sum(r.successes for r in results),
                conditions=[asdict(r) for r in results]))
            # A partial file is explicit; never mistake it for a finished report.
            out.with_suffix(".partial.json").write_text(json.dumps(report, indent=2))
    if args.partition == "validation":
        best = max(report["checkpoints"], key=lambda r: r["macro_success_rate"])
        report["selected_checkpoint"] = best["checkpoint"]
        report["selection"] = "highest validation macro success; first checkpoint wins ties"
    out.write_text(json.dumps(report, indent=2))
    out.with_suffix(".partial.json").unlink(missing_ok=True)
    print(f"[goal-eval] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
