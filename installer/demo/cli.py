"""Local-only EleSim exhibition operations."""
from __future__ import annotations

import argparse
import contextlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import yaml

from . import backup, native
from .artifact import pack, check_package
from .containers import Services
from .engine import Engine
from .ownership import Installation, write_record
from .robot import Robot
from .site import ROLES, Site


ROOT = Path(__file__).resolve().parents[2]


def ensure_stopped(inst):
    if not (inst.root/"current").is_symlink():
        return
    state = inst.current()
    if state["images"]:
        services = Services(inst, state)
        if any(services.running(r) for r in state["images"]):
            raise ValueError("Stop this installation before selecting another release")
    if "robot" in state["roles"] and Robot(inst, state).running():
        raise ValueError("Stop Robot before selecting another release")


def install(inst, args):
    key = check_package(ROOT)
    dest = inst.path(key)
    ensure_stopped(inst)
    if (dest/"installed.json").exists():
        if set(inst.version(key)["roles"]) != set(args.roles):
            raise ValueError("Release already installed with different local roles")
        inst.activate(key)
        return key
    if dest.exists():
        if dest.resolve() != dest or check_package(dest/"bundle") != key:
            raise ValueError("Unknown or incomplete release directory")
    else:
        dest.mkdir(mode=0o700, parents=True)
        shutil.copytree(ROOT, dest/"bundle", symlinks=True)
        if check_package(dest/"bundle") != key:
            raise ValueError("Bundle changed during copy")
    data = dict(owner=inst.owner, release=key, roles=args.roles, images={})
    roles = dest/"bundle/roles"
    if "robot" in args.roles:
        data["native"] = native.install(roles/"robot", inst, args.robot_seed, args.zed_libs)
        data["native_digest"] = native.fingerprint(inst.root/"native"/data["native"])
    if any(r != "robot" for r in args.roles):
        bases = dict(item.split("=", 1) for item in args.base)
        engine = Engine(inst, create=True)
        for role in args.roles:
            if role != "robot":
                data["images"][role] = engine.build(role, key, roles/role, args.base_install, bases.get(role))
    write_record(dest/"installed.json", data)
    inst.activate(key)
    return key


def parser():
    p = argparse.ArgumentParser(prog="./demo", description="EleSim 고정 시연본의 장비별 로컬 실행")
    invoked = Path(sys.argv[0]).absolute().parent
    default = invoked if (invoked/"owner.json").is_file() else Path.home()/".local/share/elesim-demo"
    p.add_argument("--prefix", type=Path, default=Path(os.environ.get("ELESIM_DEMO_HOME", default)))
    p.add_argument("--config", type=Path, help="장비 공통 site.yaml")
    sub = p.add_subparsers(dest="action", required=True)
    build = sub.add_parser("pack", help="검증된 release와 운영 명령 패키징")
    build.add_argument("--releases", type=Path, default=ROOT/"dist/releases")
    build.add_argument("--out", type=Path, required=True)
    sub.add_parser("plan", help="네 역할 통신 주소 확인")
    for action in ("install", "up", "down", "status", "logs", "check"):
        cmd = sub.add_parser(action)
        cmd.add_argument("roles", nargs="+", choices=ROLES)
        if action == "install":
            cmd.add_argument("--base-install", type=Path)
            cmd.add_argument("--base", action="append", default=[], metavar="ROLE=IMAGE")
            cmd.add_argument("--robot-seed", type=Path)
            cmd.add_argument("--zed-libs", type=Path)
        if action == "logs":
            cmd.add_argument("-f", "--follow", action="store_true")
        if action == "up":
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument("--trial", action="store_true", help="별도 도메인, 모의 Robot 전용")
            mode.add_argument("--sim-only", action="store_true", help="Genesis에서만 팔과 원통 조작")
            mode.add_argument("--measure-home-once", action="store_true",
                              help="Robot 단독 기동, 첫 수동 Home에서만 2번 단발 전류 측정 (1초, 4400 mA)")
    sub.add_parser("select").add_argument("release")
    freeze = sub.add_parser("freeze", help="중지된 설치본과 설정을 Git 바깥에 보존")
    freeze.add_argument("--out", required=True, type=Path)
    verify = sub.add_parser("verify", help="보관본 지문·내용 검사")
    verify.add_argument("folder", type=Path)
    verify.add_argument("fingerprint")
    restore = sub.add_parser("restore", help="다운로드·빌드 없이 로컬 보관본 복원")
    restore.add_argument("--archive", action="append", nargs=2, required=True,
                         metavar=("PATH", "FINGERPRINT"))
    restore.add_argument("--roles", choices=ROLES, nargs="+", default=[])
    return p


def plan(site):
    print(f"EleSim Demo / {site.scenario} / {site.network} / {site.security}")
    for host in dict.fromkeys(site.hosts[r] for r in ROLES):
        names = " ".join(r for r in ROLES if site.hosts[r] == host)
        print(f"  {host:15}    ./demo up {names}")


def operate(inst, state, args, site):
    if not set(args.roles) <= set(state["roles"]):
        raise ValueError("The requested role is not installed here")
    if args.action == "logs" and len(args.roles) != 1:
        raise ValueError("Choose one role to view its logs")
    if getattr(args, "measure_home_once", False) and args.roles != ["robot"]:
        raise ValueError("A Home measurement requires Robot alone")
    containers = [r for r in args.roles if r != "robot"]
    services = Services(inst, state) if containers else None
    robot = Robot(inst, state) if "robot" in args.roles else None
    if args.action == "status":
        print(f"Demo {state['release']}")
        for role in args.roles:
            running = (robot if role == "robot" else services).running(role)
            print(f"{role}: {'process running' if running else 'stopped'}")
    elif args.action == "logs":
        if robot:
            robot.logs(args.follow)
        else:
            services.logs(containers[0], follow=args.follow)
    elif args.action == "check":
        if services:
            for role in containers:
                pin = state["images"][role]
                services.engine.verified_image(role, state["release"], pin)
                print(f"{role} {pin['id']}")
            address = site.local_address(args.roles)
            if services.engine.desktop and site.network == "tailscale":
                services.engine.sidecar(site.desktop_install, address)
                print(f"Sidecar matched {address}")
        if robot:
            robot.check(site)
    elif args.action == "up":
        site.local_address(args.roles)
        if args.trial:
            if robot:
                raise ValueError("Never start native Robot in a rehearsal")
            site = site.rehearsal()
        if args.sim_only:
            if robot:
                raise ValueError("Never start native Robot in Sim-only mode")
            site = site.simulation()
        if services:
            services.up(site, containers)
        if robot:
            robot.up(site, measure_home_once=args.measure_home_once)
    elif args.action == "down":
        if robot:
            robot.down()
        if services:
            services.down(containers)


def main():
    os.umask(0o077)
    args = parser().parse_args()
    if args.action == "pack":
        print(pack(ROOT, args.releases, args.out))
        return
    if args.action == "verify":
        result = backup.verify(args.folder, args.fingerprint)
        print("Verified", result["release"], *result["roles"])
        return
    site = None
    if args.action in ("up", "plan", "check"):
        site = Site.load(args.config or args.prefix/"site.yaml")
        if args.action == "plan":
            return plan(site)
    if hasattr(args, "roles") and len(args.roles) != len(set(args.roles)):
        raise ValueError("Choose each role once")
    if args.action == "restore":
        sources = backup.sources(args.archive, args.roles)
    inst = Installation(args.prefix, create=args.action in ("install", "restore"))
    with inst.lock() if args.action not in ("status", "logs") else contextlib.nullcontext():
        if args.action == "install":
            print("Installed", install(inst, args), "in", inst.root)
        elif args.action == "freeze":
            ensure_stopped(inst)
            fingerprint = backup.freeze(inst, inst.current(), args.out, args.config or inst.root/"site.yaml")
            print("Backup SHA256", fingerprint)
        elif args.action == "restore":
            ensure_stopped(inst)
            print("Restored", backup.restore(inst, sources, args.config), "in", inst.root)
        elif args.action == "select":
            ensure_stopped(inst)
            inst.activate(args.release)
        else:
            operate(inst, inst.current(), args, site)


def entry():
    try:
        main()
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError,
            yaml.YAMLError, tarfile.TarError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            print(exc.stderr, file=sys.stderr)
        raise SystemExit(f"demo: {exc}") from exc
    except KeyboardInterrupt:
        raise SystemExit(130)
