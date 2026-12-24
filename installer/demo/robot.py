"""Explicit local transient systemd units. Installation never enables a service."""
from __future__ import annotations

import os
from pathlib import Path
import pwd
import subprocess
import uuid

from .engine import invoke
from .native import invocation, preflight, verify
from .ownership import read_record
from .site import local_interface, render


class Robot:
    def __init__(self, installation, state):
        self.inst, self.state = installation, state
        self.build = state["native"]
        self.dest = installation.root/"native"/self.build
        expected = dict(owner=self.inst.owner, build=self.build)
        if self.dest.resolve() != self.dest or read_record(self.dest/"built.json") != expected:
            raise ValueError("Native Robot installation changed")
        self.unit = installation.project + "-robot.service"
        self.bridge = installation.project + "-unitree.service"

    def _active(self, unit):
        result = subprocess.run(["systemctl", "show", unit, "-p", "ActiveState,LoadState,Description,Transient"],
                                text=True, capture_output=True)
        fields = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        if fields.get("LoadState") == "not-found":
            return False
        if result.returncode or not fields.get("ActiveState"):
            raise ValueError(f"Cannot verify systemd state of {unit}")
        if unit in (self.unit, self.bridge) and (
                fields.get("Description") != self.inst.owner or fields.get("Transient") != "yes"):
            raise ValueError(f"Unknown systemd service {unit}")
        return fields["ActiveState"] not in ("inactive", "failed")

    def running(self, role="robot"):
        return self._active(self.unit) or self._active(self.bridge)

    def configuration(self, site):
        address = site.hosts["robot"]
        graph = site.graph("robot", local_interface(address))
        defaults = self.inst.path(self.state["release"])/"bundle/roles/robot/config"
        folder = self.inst.root/"run"/"robot"/uuid.uuid4().hex
        render(site, "robot", defaults, graph, folder, folder)
        config = folder/"runtime.yaml"
        if site.security == "sros2":
            store = self.inst.root/"security/robot"
            if not store.is_dir() or store.is_symlink():
                raise ValueError("Missing Robot enclave")
            (folder/"keystore").symlink_to(store)
        invoke(["setfacl", "-m", "u:elesim-unitree:--x", folder.parent.parent, folder.parent, folder])
        invoke(["setfacl", "-m", "u:elesim-unitree:r--", config])
        return config

    def check(self, site):
        verify(self.inst, self.state)
        config = self.configuration(site)
        preflight(self.dest)
        invoke(invocation(self.dest, "-m", "elesim_robot.main", "--demo", "--check-hardware",
                          "--config", config), cwd=self.dest)
        return config

    def start_command(self, unit, config, *, measure_home_once=False):
        bridge = unit == self.bridge
        user = "elesim-unitree" if bridge else pwd.getpwuid(os.getuid()).pw_name
        args = ["sudo", "systemd-run", "--collect", "--unit", unit, "--description", self.inst.owner,
                "--uid", user, "--working-directory", str(self.dest), "--property=Restart=no",
                "--property=NoNewPrivileges=yes"]
        if bridge:
            args.extend(["--service-type=notify", "--gid=elesim-unitree", "--property=NotifyAccess=main",
                         "--property=UMask=0007", "--property=RuntimeDirectory=elesim-demo-unitree",
                         "--property=RuntimeDirectoryMode=0750", "--property=TimeoutStartSec=30s",
                         "--property=PrivateTmp=yes", "--property=ProtectSystem=strict",
                         "--property=ProtectHome=read-only", "--property=DevicePolicy=closed",
                         "--property=RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6 AF_NETLINK",
                         "--setenv=ROS_LOG_DIR=/run/elesim-demo-unitree/log"])
            module = ["elesim_robot.go2.unitree_bridge_daemon"]
        else:
            args.extend([f"--property=BindsTo={self.bridge}", f"--property=After={self.bridge}",
                         "--property=SupplementaryGroups=elesim-unitree", "--service-type=exec"])
            module = ["elesim_robot.main", "--demo"]
            if measure_home_once:
                module.append("--measure-home-once")
        return args + invocation(self.dest, "-m", *module, "--config", config)

    def up(self, site, *, measure_home_once=False):
        if (self.running() or self._active("elesim-robot.service")
                or self._active("elesim-unitree-bridge.service")):
            raise ValueError("A Robot or Unitree service is already active")
        config = self.check(site)
        try:
            for unit in (self.bridge, self.unit):
                invoke(self.start_command(unit, config, measure_home_once=measure_home_once))
                if not self._active(unit):
                    raise RuntimeError(f"{unit} failed to start")
        except BaseException:
            self.down()
            raise

    def down(self):
        for unit in (self.unit, self.bridge):
            if self._active(unit):
                invoke(["sudo", "systemctl", "stop", unit])

    def logs(self, follow):
        invoke(["journalctl", "-n", "120", "--no-pager", "-u", self.unit, "-u", self.bridge,
                *(["-f"] if follow else [])])
