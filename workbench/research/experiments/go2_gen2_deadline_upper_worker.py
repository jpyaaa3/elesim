"""A private evaluation adapter for the two explicit public mass contrasts.

Only the role-bound evaluation worker imports this module. The certified 1001
clock is checked by the original carrier and replayed unchanged. The loaded
plant installed by that worker is the heavier one, including during warm-up.
"""
from hashlib import sha256
from xml.etree import ElementTree as ET

import numpy as np

if __package__:
    from . import go2_gen2_carry as base
    from .go2_gen2_deadline_contract import digest
    from .go2_gen2_deadline_training_worker import _targets as approved_targets
else:
    import go2_gen2_carry as base
    from go2_gen2_deadline_contract import digest
    from go2_gen2_deadline_training_worker import _targets as approved_targets


# Injected from the checked host inventory, never read from a trial's metadata.
BOUND = None
MODELS = {
    "G": (.5,.75,"ee4cd285247103b93978e8164f6250a933241b3978290da4321ea7ff7b70cc41"),
    "H": (1.,1.5,"27f5217aa0d92ec613efccf525acaa2ecb54f6a4cd77945678839770d0d3b4d9"),
}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _tensor(v):
    return np.asarray(v["inertia_kg_m2"],dtype=float)


def _shift(d):
    return d.dot(d)*np.eye(3)-np.outer(d,d)


def _increment(low, high):
    """Independently add only the mass difference at the original object COM."""
    mode = high["mode"]
    small, large, model = MODELS[mode]
    obj, loaded = low["payload"],high["payload"]
    changed = {"model_sha256","payload","gripper_base","node9_fixed","zero_pose"}
    _require({k:v for k,v in low.items() if k not in changed}==
             {k:v for k,v in high.items() if k not in changed}
             and not high["matched_sphere"] and high["model_sha256"]==model
             and small==obj["mass_kg"] and large==loaded["mass_kg"]
             and obj["center_m"]==loaded["center_m"]==high["contact_m"]
             and np.allclose(_tensor(obj)*large/small,_tensor(loaded),rtol=0.,atol=1.e-12),
             "changed load site, shape, authority or mass")
    delta = large-small
    before,after = low["gripper_base"],high["gripper_base"]
    origin,point = np.asarray(before["center_m"]),np.asarray(obj["center_m"])
    m = before["mass_kg"]
    center = (m*origin+delta*point)/(m+delta)
    tensor = (_tensor(before)+_tensor(obj)*(delta/small)
              +m*_shift(origin-center)+delta*_shift(point-center))
    _require(all(abs(high[k]["mass_kg"]-low[k]["mass_kg"]-delta)<1.e-10
                 for k in ("gripper_base","node9_fixed","zero_pose"))
             and np.allclose(after["center_m"],center,rtol=0.,atol=1.e-11)
             and np.allclose(_tensor(after),tensor,rtol=0.,atol=1.e-11),
             "incorrect gripper mass, center or tensor")


def resolve(source, bindings):
    """Validate the two mass models and recover the exact certified low donor."""
    key = digest(source)
    _require(bindings and key in bindings, "unknown upper carrier clock")
    config = source["gen2_carry"]
    low = dict(config)
    fields = low.pop("public_reference")
    _require(set(fields)=={"robot_xml","expected"}, "different reference layout")
    low.update(fields)
    original = dict(source,gen2_carry=low)
    _require(digest(original)==bindings[key], "changed low-load donor")
    base.validate(original)
    _increment(low["expected"],config["expected"])
    for assembly in (low,config):
        _require(sha256(assembly["robot_xml"].encode()).hexdigest()==assembly["expected"]["model_sha256"],
                 "changed model bytes")
    report = config["expected"]
    cert = config["certificate"]
    _require(cert["model_sha256"]==report["source_sha256"]
             and cert["path_sha256"]==sha256(base.commanded_path(original).tobytes()).hexdigest(),
             "different command path")
    if report["mode"]=="H":
        _require(digest(cert)==report["approval_sha256"] and report["anchor_index"]==42
                 and cert["path_sha256"]==report["path_sha256"], "different H certificate")
    return original


def validate(source):
    return base.validate(resolve(source,BOUND))


def _targets(source):
    return approved_targets(resolve(source,BOUND))


def common_plant(trials):
    rows = tuple(trials)
    base.common_plant([resolve(c,BOUND) for c in rows])
    configs = [c["gen2_carry"] for c in rows]
    _require(len({c["robot_xml"] for c in configs})==1, "mixed upper mass assemblies")
    return configs[0]


def check_xml(raw, config):
    """Allow only a changed gripper inertial tag in the pristine robot."""
    base.check_xml(raw,config["public_reference"])
    xml = base.check_xml(raw,config)
    report = config["expected"]
    tag = ET.fromstring(xml).find("./link[@name='gripper_base']/inertial")
    center = np.fromstring(tag.find("origin").get("xyz"),sep=" ")
    tensor = tag.find("inertia")
    actual = [float(tensor.get(k)) for k in ("ixx","ixy","ixz","iyy","iyz","izz")]
    ref = report["gripper_base"]
    _require(float(tag.find("mass").get("value"))==ref["mass_kg"]
             and tag.find("origin").get("rpy")=="0 0 0"
             and np.array_equal(center,ref["center_m"])
             and np.array_equal(actual,_tensor(ref)[np.triu_indices(3)]),
             "upper XML inconsistent with manifest")
    return xml


class HeldTrace(base.HeldTrace):
    """The sensor capture and export methods are the original unmodified methods."""

    def __init__(self, ab, robot, arms, case):
        validate(case)
        _require(ab.URDF_HASH==case["gen2_carry"]["expected"]["model_sha256"],
                 "wrong active upper plant")
        self.ab, self.robot, self.arms = ab, robot, arms
        self.samples, self.ticks = [], []
