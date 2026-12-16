from __future__ import annotations

import argparse
from pathlib import Path

from elesim_model_builder.arm_model import build_arm_model
from elesim_model_builder.bundle import augment_physics_bundle, build_sim_bundle, publish_coacd_seed


def sim_bundle_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", default="payload/data/models/assemblies/zed-mini/assets")
    parser.add_argument("--output", default="payload/data/models/assemblies/zed-mini")
    parser.add_argument("--use-go2", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-hardware", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--mount", nargs=3, type=float, help="Override the asset connector mount (metres)")
    existing_bundle = parser.add_mutually_exclusive_group()
    existing_bundle.add_argument('--physics-only',action='store_true',help='Add physical variants to an existing valid bundle')
    existing_bundle.add_argument(
        "--coacd-seed", type=Path, help="Publish a CoACD seed with an existing valid bundle"
    )
    args = parser.parse_args()
    if args.physics_only:
        print(augment_physics_bundle(args.output))
        return
    if args.coacd_seed:
        print(publish_coacd_seed(Path(args.output), args.coacd_seed))
        return
    output = build_sim_bundle(
        asset_root=Path(args.assets),
        output_dir=Path(args.output),
        use_hardware=bool(args.use_hardware),
        use_go2=bool(args.use_go2),
        mount_xyz=tuple(args.mount) if args.mount is not None else None,
    )
    print(output)


def arm_model_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="payload/config/pilot/config.yaml")
    parser.add_argument("--assets", default="payload/data/models/assemblies/zed-mini/assets")
    parser.add_argument("--output", default="payload/data/models/arm/default.json")
    args = parser.parse_args()
    output = build_arm_model(
        config=Path(args.config),
        assets=Path(args.assets),
        output=Path(args.output),
    )
    print(output)


if __name__ == "__main__":
    sim_bundle_main()
