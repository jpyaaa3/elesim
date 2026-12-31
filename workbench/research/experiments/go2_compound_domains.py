"""Go2 H/P/X trial conditions. No initialization of Genesis or Pilot on import.

Generate the case table in the checkout, and pass those JSON cases to the
headless trial worker. The arm certificate covers the upper assembly. Contact
and tracking diagnostics at the end of each physics tick are independent.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

KEYS = ("WQ", "SE", "WE", "SQ", "AQ", "AE", "DQ", "DE")
DOMAINS = ("H1", "H2", "H3", "H4", "P1", "P2", "P3", "P4", "P5", "P6", "X1", "X2")
HOME = (-.12, 0., -np.deg2rad(34.), np.deg2rad(34.))
CAPTURE = (-.10206937, -1.52703309, -.23178031, -.13882657)
# JointApproach.tolerance; also used by live_scan for measured target settling.
TRACKING = (.001, .015, .015, .015)

# Baseline read from Genesis 1.4.5, in the GPU1 nominal P6 plant before the
# perturbation. dev-P6-B-WQ.npz domain_mass, sha256
# 2c088d50e62a88724bcede19378b2f9579ce6751770e477d9bfa61a1b1d1aca2.
NOMINAL_LIVE_KG = 19.803112030029297
INFERRED = {leg+"_"+shape for leg in ("FL","FR","RL","RR")
            for shape in ("calflower","calflower1")}


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def certify_arm():
    """Check every point on the out-and-back motion, including tracking uncertainty."""
    payload = Path(__file__).resolve().parents[3] / "payload"
    module = payload / "runtime/docker/pilot/app/elesim_pilot/robot/arm/self_collision.py"
    spec = importlib.util.spec_from_file_location("go2_trial_arm_certificate", module)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    models = payload / "data/models"
    assembly = models / "assemblies/zed-mini"
    planning = models / "planning/zed-mini"
    arm = checker.ArmSelfCollision(planning, joint_uncertainty=TRACKING)
    if arm.source_hashes["arm.urdf"] != _hash(assembly / "arm.urdf"):
        raise ValueError("planning model and physical assembly have different sources")
    certificate = arm.certify_segment(HOME, CAPTURE)
    if not certificate["accepted"]:
        raise ValueError(certificate)
    return dict(certificate, home=list(HOME), capture=list(CAPTURE),
                tracking=list(TRACKING), checker_hash=_hash(module),
                arm_hash=_hash(assembly / "arm.physics.urdf"),
                metadata_hash=_hash(planning / "metadata.json"))


def domain_cases(path, split="dev", keys=KEYS, domains=DOMAINS):
    """Predeclare unique H/P/X variants and pair their noise across controllers."""
    if split not in {"dev", "final"}:
        raise ValueError(split)
    dev = split == "dev"
    cases = []
    for domain in domains:
        if domain not in DOMAINS:
            raise ValueError(domain)
        for key in keys:
            if key not in KEYS:
                raise ValueError(key)
            capture = domain in {"H1", "X1"}
            dynamic = domain in {"H2", "X2"}
            mu = 1.
            if domain in {"P1", "X1"}:
                mu = .96 if dev else .93
            elif domain in {"P2", "X2"}:
                mu = 1.04 if dev else 1.07
            offset = (1000 if dev else 0) + 10 * DOMAINS.index(domain) + KEYS.index(key)
            case = dict(name=f"{split}-{domain}-{path}-{key}", domain=domain, split=split,
                        key=key, path=path, seed=1215200 + offset, noise_seed=1218200 + offset,
                        pose="capture" if capture else "home", dynamic=dynamic,
                        n=280 if dev else 350, mu=mu,
                        gain=(.97 if dev else .95) if domain == "P3" else 1.,
                        delay=(2 if dev else 1) if domain in {"P4", "X1"} else 0,
                        gyro_sigma=(.006 if dev else .01) if domain == "P5" else 0.,
                        push=(.3 if dev else .5) if domain in {"P6", "X2"} else 0.)
            if capture or dynamic:
                case["arm_certificate"] = certify_arm()
            cases.append(case)
    return cases


def _tensor(link):
    inertia = link.find("inertial/inertia")
    a, b, c, d, e, f = (float(inertia.get(field)) for field in
                        ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"))
    return np.array([[a,b,c], [b,d,e], [c,e,f]])


def _masses(root):
    return {link.get("name"): float(link.find("inertial/mass").get("value"))
            for link in root.findall("link") if link.find("inertial/mass") is not None}


def _update_density(root, factors):
    """Scale spatial inertia at fixed link COM. No shape, joint or origin edits."""
    for link in root.findall("link"):
        factor = factors.get(link.get("name"))
        if factor is None:
            continue
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("nonpositive density")
        for element in ("mass", "inertia"):
            attrs = link.find("inertial/" + element).attrib
            for name, value in attrs.items():
                attrs[name] = format(factor * float(value), ".16g")
        eig = np.linalg.eigvalsh(_tensor(link))
        if eig[0] <= 0 or eig[0] + eig[1] < eig[2] - 1e-12:
            raise ValueError("nonphysical inertia: " + link.get("name"))


def prepare_model(ab, case, output_root):
    """Build only H3/H4 into private temporary URDFs. Call once, before build_scene."""
    domain = case.get("domain")
    if domain not in {"H3", "H4"}:
        return None
    origin = Path(ab.MODEL).resolve()
    robot_path = origin / "robot.physics.urdf"
    if _hash(robot_path) != ab.URDF_HASH or hasattr(ab, "domain_model"):
        raise ValueError("expected fresh, pinned source assembly")
    robot = ET.parse(robot_path)
    nominal = sum(_masses(robot).values())
    arm = ET.parse(origin / "arm.physics.urdf")
    masses = _masses(arm)
    total = sum(masses.values())
    if not np.isclose(total, 4.5, atol=1e-7) or any(_masses(robot)[k] != m for k,m in masses.items()):
        raise ValueError("inconsistent installed 4.5 kg arm")
    # Shift 5% of the upper mass by changing the density of the plate and
    # housing. Their individual COM positions are unmodified. The housing COM
    # moves with the slider and lies ahead of the plate COM throughout travel.
    def local_x(name):
        origin = arm.find(f"./link[@name='{name}']/inertial/origin")
        return float(origin.get("xyz").split()[0])

    base_x = local_x("plate")
    housing_x = local_x("housing") + HOME[0]
    if housing_x <= base_x:
        raise ValueError("expected housing to be forward of plate")
    fraction = case.get("train_fraction", .05)
    if not (0. < fraction <= .05) or (fraction != .05 and case.get("split") != "train"):
        raise ValueError("Only the training split can vary the upper mass fraction")
    delta = total * fraction
    factors = {k: 1.+fraction for k in masses} if domain == "H3" else {
        "plate": 1 - delta / masses["plate"], "housing": 1 + delta / masses["housing"]}
    _update_density(arm, factors)
    _update_density(robot, factors)
    changed = _masses(arm)
    expected = total + (delta if domain == "H3" else 0.)
    if not np.isclose(sum(changed.values()), expected, rtol=0., atol=1e-9):
        raise ValueError("unexpected modified mass")
    # Keep assets relative to the new URDF without copying or modifying them.
    ab.domain_tmp = tempfile.TemporaryDirectory(prefix="go2-trial-")
    dest = Path(ab.domain_tmp.name)
    (dest / "assets").symlink_to(origin / "assets", target_is_directory=True)
    arm.write(dest / "arm.physics.urdf")
    robot.write(dest / "robot.physics.urdf")
    ab.MODEL = dest
    ab.URDF_HASH = _hash(dest / "robot.physics.urdf")
    ab.domain_model = dict(domain=domain, fraction=fraction, robot_hash=ab.URDF_HASH, source_hash=_hash(robot_path),
                           arm_hash=_hash(dest / "arm.physics.urdf"), factors=factors,
                           upper_kg=sum(changed.values()), total_kg=sum(_masses(robot).values()),
                           nominal_urdf_kg=nominal, nominal_live_kg=NOMINAL_LIVE_KG,
                           expected_live_kg=NOMINAL_LIVE_KG + expected - total,
                           upper_com_dx_m=0. if domain=="H3" else delta*(housing_x-base_x)/total)
    prefix = "train-" if case.get("split")=="train" else ""
    out = Path(output_root) / (prefix + domain + "-model.json")
    out.write_text(json.dumps(ab.domain_model, indent=2))
    return ab.domain_model


def _verify_mass(model, urdf, measured):
    """Check all declared masses and the independent nominal-to-variant delta.

    With fixed links unmerged, Genesis assigns mass to collision-only calf
    shapes. Their inferred mass is not present in the XML's <inertial> sum.
    """
    expected = _masses(urdf)
    if set(measured) != set(expected) | INFERRED:
        raise ValueError(("unexpected link set", set(measured) ^ (set(expected) | INFERRED)))
    for name, mass in expected.items():
        if not np.isclose(measured[name], mass, rtol=1e-4, atol=1e-6):
            raise ValueError((name, measured[name], mass))
    free_mass = sum(measured[k] for k in INFERRED)
    if (any(not measured[k] > 0. for k in INFERRED)
            or not np.isclose(free_mass, model["nominal_live_kg"] - model["nominal_urdf_kg"],
                              rtol=0., atol=2e-5)):
        raise ValueError(("unexpected inferred calf mass", free_mass))
    total = sum(measured.values())
    if not np.isclose(total, model["expected_live_kg"], rtol=0., atol=2e-5):
        raise ValueError(("live mass differs from model", total, model["expected_live_kg"]))


def arm_target(case, k):
    if case.get("dynamic"):
        # A smooth reparameterization stays on the continuously checked segment.
        x = np.clip(k / case["n"], 0., 1.)
        t = 1 - abs(2*x-1)
        f = t*t*(3-2*t)
        return np.asarray(HOME) + f*(np.asarray(CAPTURE)-HOME)
    return np.asarray(CAPTURE if case.get("pose") == "capture" else HOME)


class Sensor:
    def __init__(self, case):
        self.delay = int(case.get("delay", 0))
        self.history = deque(maxlen=self.delay + 1)
        sigma = case.get("gyro_sigma", 0.)
        self.noise = np.random.default_rng(case.get("noise_seed", 0)).normal(
            0., sigma, (case.get("n",350)+221, 3)) if sigma else None
        self.tick = 0

    def observe(self, k, sample):
        if k != self.tick:
            raise ValueError("provide each 100 Hz observation once")
        self.tick += 1
        self.history.append(sample)
        delayed = self.history[0]
        if self.noise is None:
            return delayed
        return replace(delayed, omega=delayed.omega + self.noise[k][None])


class Domain:
    """Per-episode H/P/X instrumentation, independent of control ownership."""
    def __init__(self, case, resources, ab):
        self.case = case
        self.ab = ab
        self.sensor = Sensor(case)
        scene, self.robot, _, names, arms, self.mpc, _ = resources
        self.gain = case.get("gain", 1.)
        self.push = case.get("push", 0.)
        self.capture = case.get("pose") == "capture"
        self.model = getattr(ab, "domain_model", None)
        requested = case.get("domain") if case.get("domain") in ("H3", "H4") else None
        if (self.model or {}).get("domain") != requested:
            raise ValueError("H3/H4 require separate processes with prepare_model")
        if self.model and self.model.get('fraction',.05)!=case.get('train_fraction',.05):
            raise ValueError("H3/H4 mass parameters must match the process model")
        self.active_arm = self.capture or case.get("dynamic") or self.model is not None
        if self.capture or case.get("dynamic"):
            cert = case["arm_certificate"]
            if (not cert["accepted"] or cert["arm_hash"] != _hash(ab.MODEL / "arm.physics.urdf")
                    or tuple(cert["home"]) != HOME or tuple(cert["capture"]) != CAPTURE
                    or tuple(cert["tracking"]) != TRACKING):
                raise ValueError("invalid arm certificate")
        if self.active_arm:
            self.arm_links = {self.robot.get_link(l.get("name")).idx for l in
                              ET.parse(ab.MODEL / "arm.physics.urdf").findall("link")}
            self.arm_ids = [i for name,i in zip(names,arms) if "claw" not in name]
            if len(self.arm_ids)!=12 or names[:2]!=['j_plate_housing','j_housing_wedge']:
                raise ValueError("arm joint order changed")
        self.live_mass = float(ab.array(self.robot.get_links_mass()).sum()) if self.push or self.model or case.get("gen2_probe") else 0.
        self.changed_links = {}
        if self.model:
            live = ab.array(self.robot.get_links_mass()).reshape(-1)
            self.changed_links = {link.name: float(live[link.idx_local]) for link in self.robot.links}
            print("DOMAIN_MASS", self.live_mass, self.model["expected_live_kg"], self.changed_links, flush=True)
            _verify_mass(self.model, ET.parse(ab.MODEL / "robot.physics.urdf"), self.changed_links)
        self.targets, self.measured, self.forces, self.contacts = [], [], [], []
        self.actor_inputs = []
        self.capture_ref = None

    def target_at(self,k):
        if hasattr(self,"probe_path"):
            return self.probe_path[min(k,len(self.probe_path)-1)]
        return arm_target(self.case,k)

    def arm(self, k):
        q = self.target_at(k)
        if self.mpc is not None:
            self.mpc.set_arm_q_for_metrics(tuple(q))
        return q

    def arm_velocity(self, k):
        if not self.case.get("dynamic"):
            return None
        return (self.target_at(k) - self.target_at(max(0,k-1))) / .01

    def observe(self, k, sample):
        sensed = self.sensor.observe(k, sample)
        if self.sensor.delay or self.sensor.noise is not None:
            # Snapshot before actor invocation. Keep score inputs on the raw path.
            self.actor_inputs.append(np.concatenate([
                x.reshape(-1) for x in (sensed.pos,sensed.rpy,sensed.loads,sensed.world_velocity,
                                         sensed.omega,sensed.q,sensed.dq,sensed.feet)]))
        return sensed

    def stand(self, s, gait):
        if not self.capture:
            return gait.in_stand(s)
        if self.capture_ref is None:
            if not s.planted():
                raise ValueError("capture preparation has not settled")
            self.capture_ref = {
                "joints":s.q[0].copy(), "feet":s.rot.apply((s.feet-s.pos[:,None])[0]),
                "body":s.pos[0].copy(),"rpy":s.rpy[0].copy(),"loads":s.loads[0].copy()}
        original = gait.ref
        try:
            gait.ref = self.capture_ref
            return gait.in_stand(s)
        finally:
            gait.ref = original

    def before_step(self, k, s):
        if self.push and 100 <= k < 110:
            direction = 1 if "Q" in self.case["key"] else -1
            axis = self.case.get('train_push_axis')
            if axis is not None:
                if self.case.get('split') != 'train' or axis not in ('+x', '-x', '+y', '-y'):
                    raise ValueError('Unregistered training impulse')
                direction = 1 if axis[0] == '+' else -1
            vector = np.zeros(3)
            vector[0 if axis and axis[1] == 'x' else 1] = direction*self.push*self.live_mass
            force = s.rot.inv().apply(vector).reshape(1,3)
            base = self.robot.get_link("base")
            self.robot.apply_links_external_wrench(
                force=force,links_idx_local=[base.idx_local],ref=self.ab.gs.link_ref_frame.link_COM)
            self.forces.append([k,*force[0]])

    def after_step(self, k):
        if not self.active_arm:
            return
        # Read before the next arm write can overwrite the state and contacts.
        q = self.ab.array(self.robot.get_dofs_position(dofs_idx_local=self.arm_ids)).copy()
        target = self.target_at(k)
        self.measured.append(q)
        self.targets.append(target)
        data = self.robot.get_contacts(is_padded=True)
        valid = data["valid_mask"]
        a = self.ab.array(data["link_a"][valid])
        b = self.ab.array(data["link_b"][valid])
        for i,j in zip(a,b):
            if i in self.arm_links or j in self.arm_links:
                self.contacts.append([k,int(i),int(j)])

    def export(self):
        trace = dict(domain_force=np.asarray(self.forces).reshape(-1,4),
                     domain_contacts=np.asarray(self.contacts,dtype=int).reshape(-1,3),
                     domain_mass=np.array(self.live_mass),domain_live_links=json.dumps(self.changed_links),
                     domain_ticks=self.sensor.tick)
        if self.sensor.noise is not None:
            trace["domain_gyro_noise"] = self.sensor.noise[:self.sensor.tick]
        if self.actor_inputs:
            trace["domain_sensed"] = np.array(self.actor_inputs)
        if self.capture_ref is not None:
            trace.update({"capture_"+k:value for k,value in self.capture_ref.items()})
        if self.measured:
            target, actual = np.array(self.targets), np.array(self.measured)
            error = np.abs(actual - np.repeat(target, [1,1,5,5], axis=1))
            ratio = error / np.repeat(TRACKING,[1,1,5,5])
            trace.update(arm_target=target, arm_measured=actual, arm_max_ratio=float(ratio.max()),
                         arm_tracking_ok=bool(ratio.max()<=1. and not self.contacts))
        return trace
