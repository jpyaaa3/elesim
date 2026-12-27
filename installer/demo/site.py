"""Render the same static DDS graph from one small site file on every machine."""
from __future__ import annotations

from dataclasses import dataclass, replace
import fcntl
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path
import pwd
import os
import re
import socket
import struct
import xml.etree.ElementTree as ET

import yaml


ROLES = ("ui", "pilot", "sim", "robot")
TEMPLATES = {"ui": "default.yaml", "pilot": "runtime.yaml", "sim": "runtime.yaml",
             "robot": "default.yaml"}
DOMAIN = 42
SYSTEM = "elesim_demo"
PARTICIPANTS = 16
FIRST_PORT = 7400 + 250 * DOMAIN + 10
LAST_PORT = FIRST_PORT + 2 * PARTICIPANTS - 1
PORTS = f"{FIRST_PORT}-{LAST_PORT}"
LAN = tuple(map(IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))
TAILSCALE = (IPv4Network("100.64.0.0/10"),)
_INTERFACE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,14}")


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value) or not all(type(k) is str for k in mapping):
            raise ValueError("Use unique string keys in site.yaml")
        return mapping


def _mapping(value, fields, name):
    if type(value) is not dict or value.keys() - set(fields):
        raise ValueError(f"Unexpected {name}. Allowed keys are {', '.join(fields)}")
    return value


def _path(value, root="/"):
    if (not isinstance(value, str) or not value.startswith(root)
            or ".." in Path(value).parts or "\0" in value or "\n" in value):
        raise ValueError(f"Expected an absolute path under {root}")
    return value


@dataclass(frozen=True)
class Hardware:
    device: str = "/dev/ttyUSB0"
    imu_device: str = ""
    baudrate: int = 57600
    unitree_interface: str = "eth0"
    unitree_workspace: str = "/opt/unitree_ros2"
    unitree_domain: int = 0

    def __post_init__(self):
        _path(self.device, "/dev/")
        if self.imu_device:
            _path(self.imu_device, "/dev/")
        _path(self.unitree_workspace)
        if type(self.baudrate) is not int or self.baudrate not in (57600, 1000000):
            raise ValueError("Use a verified 57600 or 1000000 baud arm setup")
        if (not isinstance(self.unitree_interface, str) or not _INTERFACE.fullmatch(self.unitree_interface)
                or self.unitree_interface in {"lo", "tailscale0"}
                or type(self.unitree_domain) is not int or not 0 <= self.unitree_domain <= 232
                or self.unitree_domain == DOMAIN or self.imu_device == self.device):
            raise ValueError("Check serial devices and private Unitree interface/domain")


@dataclass(frozen=True)
class Site:
    network: str
    hosts: dict[str, str]
    scenario: str
    robot: Hardware
    desktop_install: str = ""
    sim_gpu: int = 0
    security: str = "trusted-network"
    trial: bool = False
    sim_only: bool = False

    @classmethod
    def load(cls, path):
        raw = _mapping(yaml.load(Path(path).read_text(), Loader=_UniqueLoader),
                       [key for key in cls.__dataclass_fields__ if key not in ("trial", "sim_only")], "site")
        network = raw.get("network")
        if network not in ("lan", "tailscale") or raw.get("scenario") != "cylinder_100":
            raise ValueError("Select network lan/tailscale and scenario cylinder_100")
        ranges = LAN if network == "lan" else TAILSCALE
        hosts = _mapping(raw.get("hosts"), ROLES, "hosts")
        for name in ROLES:
            addr = hosts.get(name)
            if not isinstance(addr, str) or not any(IPv4Address(addr) in block for block in ranges):
                raise ValueError(f"Missing or invalid {network} IPv4 address for {name}")
        if raw.get("security", cls.security) not in ("trusted-network", "sros2"):
            raise ValueError("security must be trusted-network or sros2")
        gpu = raw.get("sim_gpu", 0)
        if type(gpu) is not int or gpu < 0:
            raise ValueError("sim_gpu must be a non-negative device index")
        if "desktop_install" in raw:
            _path(raw["desktop_install"])
        raw["robot"] = Hardware(**_mapping(raw.get("robot", {}), Hardware.__dataclass_fields__, "robot"))
        return cls(**raw)

    def local_address(self, roles):
        if not roles or not set(roles) <= set(ROLES) or len(set(roles)) != len(roles):
            raise ValueError("Choose each local role once")
        addresses = {self.hosts[role] for role in roles}
        if len(addresses) != 1:
            raise ValueError("Run only roles at one local address in each command")
        return addresses.pop()

    def rehearsal(self):
        if self.sim_only or self.security != "trusted-network":
            raise ValueError("Use the isolated rehearsal only on the trusted demo network")
        return replace(self, hosts=dict(self.hosts, robot=self.hosts["pilot"]), trial=True)

    def simulation(self):
        if self.trial:
            raise ValueError("Choose either Sim-only or the mock Robot rehearsal")
        return replace(self, sim_only=True)

    def graph(self, role, interface, *, desktop_lan=False):
        if not _INTERFACE.fullmatch(interface):
            raise ValueError("Invalid DDS network interface")
        if desktop_lan and (role == "robot" or self.network != "lan" or interface != "eth0"):
            raise ValueError("Desktop LAN uses Docker eth0 for container roles only")
        if role == "robot" and interface == self.robot.unitree_interface:
            raise ValueError("Unitree must use a separate private NIC")
        local = self.hosts[role]
        peers = tuple(sorted({address for name, address in self.hosts.items()
                              if not (self.sim_only and name == "robot")} - {local}))
        # A same-namespace peer needs an explicit local discovery seed too.
        own = "127.0.0.1" if desktop_lan else local
        if (self.trial or self.sim_only) and role == "robot":
            raise ValueError("The rehearsal graph cannot start a native Robot")
        offset = 2 if self.sim_only else int(self.trial)
        return Graph(interface, (*peers, own), local if desktop_lan else "", DOMAIN + offset)


def local_interface(address):
    """Use the DDS address in this namespace. SSH aliases play no role."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for _, name in socket.if_nameindex():
            try:
                data = fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s", name.encode()))
            except OSError:
                continue
            if socket.inet_ntoa(data[20:24]) == address:
                return name
    raise ValueError(f"No local Linux interface owns DDS address {address}")


@dataclass(frozen=True)
class Graph:
    interface: str
    peers: tuple[str, ...]
    external: str = ""
    domain: int = DOMAIN

    @property
    def ports(self):
        offset = (self.domain - DOMAIN)*250
        return f"{FIRST_PORT+offset}-{LAST_PORT+offset}"

    def xml(self):
        root = ET.Element("CycloneDDS")
        domain = ET.SubElement(root, "Domain", id=str(self.domain))
        general = ET.SubElement(domain, "General")
        ET.SubElement(general, "Transport").text = "udp"
        ET.SubElement(general, "AllowMulticast").text = "false"
        ET.SubElement(ET.SubElement(general, "Interfaces"), "NetworkInterface", name=self.interface)
        if self.external:
            # Publish this namespace's unicast ports one-to-one. Translate
            # only our own locators. Other LAN machines are directly routed.
            ET.SubElement(general, "ExternalNetworkAddress").text = self.external
            ET.SubElement(general, "ExternalNetworkMask").text = "255.255.255.255"
        ET.SubElement(general, "FragmentSize").text = "1100 B"
        ET.SubElement(general, "MaxMessageSize").text = "1200 B"
        discovery = ET.SubElement(domain, "Discovery")
        ET.SubElement(discovery, "ParticipantIndex").text = "auto"
        ET.SubElement(discovery, "MaxAutoParticipantIndex").text = str(PARTICIPANTS-1)
        peers = ET.SubElement(discovery, "Peers")
        for addr in self.peers:
            ET.SubElement(peers, "Peer", address=addr)
        ET.indent(root)
        return ET.tostring(root, encoding="unicode") + "\n"


def role_settings(site, role, defaults, graph, runtime_dir):
    """Derive a role-owned runtime config. No source file gets edited."""
    cfg = yaml.safe_load((Path(defaults) / TEMPLATES[role]).read_text())
    dds = cfg["dds"]
    system = SYSTEM + ("_sim" if site.sim_only else "_trial" if site.trial else "")
    dds.update(system_id=system, domain_id=graph.domain, rmw_implementation="rmw_cyclonedds_cpp",
               discovery_mode="static", static_peers=list(graph.peers), network_interface=graph.interface,
               vendor_config=str(runtime_dir / "cyclonedds.xml"), security_profile=site.security,
               keystore="", enclave="")
    if site.security == "sros2":
        dds.update(keystore=str(runtime_dir / "keystore"), enclave=f"/{SYSTEM}/{role}")
    if role == "pilot":
        cfg["runtime"]["active_target"] = "sim-default" if site.sim_only else "robot-go2"
    elif role == "ui":
        cfg["presentation"].update(use_hardware=not site.sim_only, show_zed_preview=not site.sim_only)
    elif role == "sim":
        cfg["runtime"]["mirror_robot_id"] = "" if site.sim_only else "robot-go2"
    else:
        hw = site.robot
        cfg["runtime"].update(device=hw.device, imu_device=hw.imu_device, use_go2=True)
        cfg["arm"].update(baudrate=hw.baudrate, current_limit_ma=4400)
        cfg["arm"].setdefault("roll_current_limit_ma", cfg["arm"]["current_limit_ma"])
        # The research bridge defaults to Damp on exit. An exhibition
        # service restart must never request a change in support or gait.
        cfg["go2"].update(network_interface=hw.unitree_interface, ros_domain_id=hw.unitree_domain,
                          stand_on_start="none", gait_on_start="none", shutdown_mode="stop",
                          stop_on_zero_vel=True,
                          ros_workspace=hw.unitree_workspace,
                          ipc_robot_user=pwd.getpwuid(os.getuid()).pw_name,
                          ipc_socket_path="/run/elesim-demo-unitree/bridge.sock")
    return cfg


def render(site, role, defaults, graph, dest, runtime_dir):
    dest = Path(dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    cfg = role_settings(site, role, defaults, graph, Path(runtime_dir))
    (dest / "runtime.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (dest / "cyclonedds.xml").write_text(graph.xml())
    if role == "sim":
        app = yaml.safe_load((Path(defaults) / "config.yaml").read_text())
        app["robot"]["go2"]["locomotion"]["general"].update(
            mirror_from_host=not site.sim_only, home_gait_enabled=False)
        app["simulation"]["cameras"]["observer"].update(
            pos=[1.28, 1.48, 1.02], lookat=[.16, .04, .53])
        app["mode"] = "remote"
        (dest / "config.yaml").write_text(yaml.safe_dump(app, sort_keys=False))
