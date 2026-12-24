"""One scoped Compose service per operator-selected role, without remote control."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time
import uuid

import yaml

from .artifact import identity, inventory
from .engine import Engine, OWNER, ROLE, assert_labels, invoke, labels
from .ownership import read_record, write_record
from .site import local_interface, render


def bind(src, target, *, readonly=True):
    return dict(type="bind", source=str(src), target=target, read_only=readonly,
                bind={"create_host_path": False})


def role_service(role, image, site, graph, network, run):
    service = dict(image=image, command=[role], restart="no", pull_policy="never",
                   network_mode=network, init=True, stop_grace_period="20s",
                   environment={"DEMO_INTERFACE": graph.interface, "DEMO_DDS_ADDRESS": site.hosts[role],
                                "DEMO_EXTERNAL": graph.external, "NVIDIA_VISIBLE_DEVICES": "void",
                                "ELESIM_DEMO_TRIAL": str(int(site.trial)),
                                "ELESIM_DEMO_SIM_ONLY": str(int(site.sim_only))},
                   volumes=[bind(run, "/demo")])
    env, mounts = service["environment"], service["volumes"]
    if site.security == "sros2":
        store = run.parents[2]/"security"/role
        if not store.is_dir() or store.is_symlink():
            raise ValueError(f"Missing assigned keystore {store}")
        mounts.append(bind(store, "/demo/keystore"))
    if role == "ui":
        display = os.environ.get("DISPLAY", "")
        if not display or not Path("/tmp/.X11-unix").is_dir():
            raise ValueError("UI needs the local X11/WSLg display")
        env.update(DISPLAY=display, LIBGL_ALWAYS_SOFTWARE="1", PYOPENGL_PLATFORM="glx")
        mounts.append(bind("/tmp/.X11-unix", "/tmp/.X11-unix"))
        auth = Path(os.environ.get("XAUTHORITY") or Path.home()/".Xauthority")
        if auth.is_file():
            mounts.append(bind(auth, "/demo-xauth"))
            env["XAUTHORITY"] = "/demo-xauth"
    elif role == "sim":
        mounts.append(bind(run/"config.yaml", "/opt/elesim/config/config.yaml"))
        env.pop("NVIDIA_VISIBLE_DEVICES")
        env.update(NVIDIA_DRIVER_CAPABILITIES="compute,utility,graphics,video",
                   PYOPENGL_PLATFORM="egl", ELESIM_SIM_DEV_REBUILD="0", HF_HUB_OFFLINE="1")
        service["deploy"] = {"resources": {"reservations": {"devices": [
            {"driver": "nvidia", "device_ids": [str(site.sim_gpu)], "capabilities": ["gpu"]}]}}}
        service["shm_size"] = "2gb"
    return service


class Services:
    def __init__(self, installation, state):
        self.inst, self.state = installation, state
        self.engine = Engine(installation)
        self.key = state["release"]
        self.docker = self.engine.docker

    def _name(self, role):
        return self.inst.project + "-" + role

    def _record(self, role):
        return self.inst.root/"run"/role/"resource.json"

    def _owned(self, role):
        name = self._name(role)
        meta = self.engine.inspect("container", name, optional=True)
        if meta is None:
            return None
        record = read_record(self._record(role))
        assert_labels(meta, {OWNER: self.inst.owner, ROLE: role, "com.docker.compose.project": name,
                             "com.docker.compose.service": role})
        if record["id"] != meta["Id"] or record["image"] != meta["Image"]:
            raise ValueError(f"Unrecorded container at {name}")
        return meta

    def _start(self, role, service, image_id):
        name = self._name(role)
        service.update(container_name=name, labels=labels(self.inst, role, self.key))
        service["labels"]["io.elesim.install_uuid"] = self.inst.owner
        service["logging"] = {"driver": "local", "options": {"max-size": "10m", "max-file": "3"}}
        data = {"name": name, "services": {role: service}}
        record = self._record(role)
        record.parent.mkdir(parents=True, exist_ok=True)
        compose = record.parent/"compose.yaml"
        meta = self._owned(role)
        if meta and meta["State"]["Running"]:
            raise ValueError(f"{role} is running. Stop it before changing its configuration")
        if meta:
            self._archive(role, meta["Id"])
            invoke([*self.docker, "container", "rm", meta["Id"]])
        if compose.is_symlink() or compose.parent.resolve() != compose.parent:
            raise ValueError("Refusing linked runtime path")
        compose.write_text(yaml.safe_dump(data, sort_keys=False))
        command = [*self.docker, "compose", "--project-name", name, "-f", compose]
        invoke([*command, "create", "--pull", "never", "--no-build", role])
        meta = self.engine.inspect("container", name)
        assert_labels(meta, {**labels(self.inst, role, self.key), "com.docker.compose.project": name,
                             "com.docker.compose.service": role})
        if meta["Image"] != image_id:
            raise ValueError("Resolved image changed. Refusing to start")
        write_record(record, dict(id=meta["Id"], image=meta["Image"], release=self.key,
                                  compose=identity(data)))
        invoke([*self.docker, "container", "start", meta["Id"]])
        return meta["Id"]

    def _archive(self, role, identifier):
        folder = self.inst.root/"logs"/role
        if folder.resolve() != folder:
            raise ValueError("Refusing linked log path")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = folder/f"{identifier}-{time.time_ns()}.log"
        with path.open("xb") as stream:
            invoke([*self.docker, "logs", "--timestamps", identifier],
                   stdout=stream, stderr=subprocess.STDOUT)

    def _sim_cache(self, image, service):
        assets = self.inst.path(self.key)/"bundle/roles/sim/data"
        fingerprint = identity([image["base_id"], inventory(assets)])[:20]
        folder = self.inst.root/"sim-cache"/fingerprint
        for name in (".cache", ".nv"):
            path = folder/name
            if path.resolve() != path:
                raise ValueError("Refusing linked Sim cache")
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
            service["volumes"].append(bind(path, "/var/lib/elesim/" + name, readonly=False))

    def _lan_namespace(self, site, role, graph, image):
        # Share only a network namespace. Cyclone itself advertises the LAN
        # locators, with a fixed one-to-one range for participant indices 0..15.
        port_mapping = f"{site.hosts[role]}:{graph.ports}:{graph.ports}/udp"
        existing = self._owned("lan")
        if existing and existing["State"]["Running"]:
            record = read_record(self._record("lan"))
            if record.get("ports") != port_mapping or record["release"] != self.key:
                raise ValueError("Stop the previous Desktop LAN deployment first")
            return existing["Id"]
        service = dict(image=image["ref"], pull_policy="never", network_mode="bridge", restart="no",
                       entrypoint=["/bin/sleep", "infinity"], command=[], ports=[port_mapping])
        container = self._start("lan", service, image["id"])
        marker = self._record("lan")
        write_record(marker, dict(read_record(marker), ports=port_mapping))
        return container

    def up(self, site, roles):
        address = site.local_address(roles)
        if not set(roles) <= set(self.state["roles"]):
            raise ValueError("Build every requested role before launch")
        for role in roles:
            self.engine.verified_image(role, self.key, self.state["images"][role])
            if self.running(role):
                raise ValueError(f"{role} is already running")
        desktop_lan = self.engine.desktop and site.network == "lan"
        if self.engine.desktop:
            interface = "eth0" if desktop_lan else "tailscale0"
            sidecar = None if desktop_lan else self.engine.sidecar(site.desktop_install, address)
        else:
            interface, sidecar = local_interface(address), None
        try:
            for role in roles:
                image = self.state["images"][role]
                graph = site.graph(role, interface, desktop_lan=desktop_lan)
                if desktop_lan:
                    sidecar = self._lan_namespace(site, role, graph, image)
                network = f"container:{sidecar}" if sidecar else "host"
                run = self._record(role).parent / uuid.uuid4().hex
                defaults = self.inst.path(self.key)/"bundle/roles"/role/"config"
                render(site, role, defaults, graph, run, "/demo")
                service = role_service(role, image["ref"], site, graph, network, run)
                if role == "sim":
                    self._sim_cache(image, service)
                self._start(role, service, image["id"])
            time.sleep(1.)
            for role in roles:
                if not self.running(role):
                    self.logs(role, follow=False)
                    raise RuntimeError(f"{role} exited during startup")
                print(f"{role} started. Verify DDS and media separately")
        except BaseException:
            # Never disturb roles that were running before this batch.
            self.down(roles)
            raise

    def running(self, role):
        meta = self._owned(role)
        return bool(meta and meta["State"]["Running"])

    def down(self, roles):
        for role in roles:
            meta = self._owned(role)
            if meta and meta["State"]["Running"]:
                invoke([*self.docker, "stop", "-t", "20", meta["Id"]])
        if self.engine.desktop and not any(self.running(r) for r in self.state["images"]):
            lan = self._owned("lan")
            if lan and lan["State"]["Running"]:
                invoke([*self.docker, "stop", "-t", "3", lan["Id"]])

    def logs(self, role, *, follow):
        meta = self._owned(role)
        if meta is None:
            raise ValueError(f"{role} has not started")
        invoke([*self.docker, "logs", "--tail", "120", *(["-f"] if follow else []), meta["Id"]])
