"""Only staged inertials may vary during held transport diagnostics."""
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_carry import assembly, validate, HeldTrace
from workbench.research.experiments.go2_gen2_payload import MODEL
from workbench.research.support.go2_gen2_carry_plan import panels
from workbench.research.analysis.go2_gen2_held import walking_geometry


@pytest.fixture(scope="module")
def groups():
    return dict(panels())


def test_transport_plant_scope_and_cleanup(groups, tmp_path):
    src = tmp_path/"model"
    src.mkdir()
    raw = MODEL.read_bytes()
    f = src/"robot.physics.urdf"
    f.write_bytes(raw)
    sig = sha256(raw).hexdigest()
    ab = SimpleNamespace(MODEL=src,URDF_HASH=sig)
    for key, cases in groups.items():
        assert len(cases) == len({c["key"] for c in cases}) == 8
        with assembly(ab, cases, tmp_path):
            plant = ab.MODEL
            assert plant != src
            assert ab.URDF_HASH == sha256((plant/f.name).read_bytes()).hexdigest()
            assert (sig == ab.URDF_HASH) == (key == "empty")
        assert not plant.exists() and ab.MODEL == src and ab.URDF_HASH == sig
    with pytest.raises(RuntimeError):
        with assembly(ab,groups["cylinder"],tmp_path):
            raise RuntimeError("aborted simulation")
    assert ab.MODEL == src and ab.URDF_HASH == sig and f.read_bytes() == raw
    with pytest.raises(ValueError,match="mixed assemblies"):
        with assembly(ab,[groups["tip"][0],groups["matched"][0]],tmp_path):
            pytest.fail("mixed model accepted")


def test_reject_changed_hold_and_incomplete_samples(groups):
    c = groups["cylinder"][0]
    plant = c["gen2_carry"]
    assert c["tail"] == 300 and plant["certificate"]["path_samples"] == 866
    for change in (dict(tail=220), dict(n=400), dict(push=True), dict(train_block=0),
                   dict(gen2_carry=dict(plant,static_pose=[0]*4)),
                   dict(gen2_carry=dict(plant,certificate=dict(plant["certificate"],anchor_index=1)))):
        with pytest.raises(ValueError):
            validate(dict(c,**change))
    z = dict(write=np.zeros(685),fault="",held_ticks=np.arange(-180,686))
    z["held_ticks"][20] -= 1
    with pytest.raises(ValueError,match="timeline"):
        walking_geometry(z,c)


def test_trace_sequence(groups):
    c = groups["empty"][0]
    ab = SimpleNamespace(array=np.asarray,URDF_HASH=c["gen2_carry"]["expected"]["model_sha256"])
    robot = SimpleNamespace(get_dofs_position=lambda **kwargs:np.zeros(14),
                            get_links_pos=lambda:np.ones(3),get_links_quat=lambda:np.arange(4))
    trace = HeldTrace(ab, robot, np.arange(14), c)
    trace.capture(-180)
    trace.capture(-179)
    with pytest.raises(ValueError,match="missing held sample"):
        trace.capture(-177)
    assert np.shape(trace.samples) == (2,21)


def test_loaded_actor_requires_exact_role_and_parent(groups, tmp_path):
    from workbench.research.support.go2_gen2_transport import ALIGNED_BLOCKS, expand
    parents = {}
    for name in ALIGNED_BLOCKS:
        path = tmp_path/(name+"-v3.npz")
        path.write_bytes(name.encode())
        parents[name] = path
    rows = expand(groups["tip"], parents)
    assert len(rows) == len({c["name"] for c in rows}) == 56
    for c in rows:
        validate(c)
    c = next(x for x in rows if x["gen2_screen"] == "off226101")
    for change in (dict(ablate="off_walk"), dict(gen2_screen="off226102"),
                   dict(robust=dict(c["robust"],mode="pulse")), dict(train_block=0)):
        with pytest.raises(ValueError):
            validate(dict(c, **change))
    parents["dr226101"].write_bytes(b"replaced")
    with pytest.raises(ValueError,match="weights"):
        validate(c)


def test_batch_different_strokes_only_on_identical_certified_plant(groups):
    from workbench.research.experiments.go2_gen2_carry import common_plant
    from workbench.research.support.go2_gen2_carry_plan import rail_panels

    long = dict(rail_panels(65, 200))
    short = dict(rail_panels(32, 152))
    for key in long:
        a, b = long[key][0], short[key][1]
        cfg = b["gen2_carry"]
        assert cfg["certificate"]["path_sha256"] != a["gen2_carry"]["certificate"]["path_sha256"]
        assert common_plant([a,b]) is a["gen2_carry"]
        with pytest.raises(ValueError,match="mixed assemblies"):
            common_plant([a, groups[key][0]])
        with pytest.raises(ValueError,match="mixed assemblies"):
            common_plant([a, dict(b,gen2_carry=dict(cfg,robot_xml=cfg["robot_xml"]+" "))])
        with pytest.raises(ValueError,match="invalid held path|unregistered rail trajectory"):
            common_plant([a,dict(b,gen2_carry=a["gen2_carry"])])
    with pytest.raises(ValueError,match="unbound H mass"):
        a, b = long["cylinder"][0], short["cylinder"][1]
        common_plant([a,dict(b,gen2_carry=dict(b["gen2_carry"],expected=a["gen2_carry"]["expected"]))])
    with pytest.raises(ValueError,match="empty assembly"):
        common_plant([])


def test_moving_training_clock_checks_parent_and_ablation(tmp_path):
    from workbench.research.experiments.go2_gen2_credit_clock import contract
    from workbench.research.experiments.go2_gen2_run import initialize
    from workbench.research.experiments.go2_gen2_actor import save, SHAPE
    from workbench.research.support.go2_gen2_carry_plan import rail_panels
    from workbench.research.support.go2_gen2_loaded_pair import paired_update

    c = dict(rail_panels(50,188,tip_kg=.24,cylinder_kg=.155))["cylinder"][0]
    parent = tmp_path/"dr226101-v3.npz"
    save(parent,np.zeros(SHAPE),np.zeros(SHAPE),3)
    c = dict(c,name="open-"+c["name"])
    with pytest.raises(ValueError,match="distinct open"):
        paired_update([dict(c,key=k) for k in "WQ WE SQ SE AQ AE DQ DE".split()],226101,parent)
    tag="dr226101"
    start=dict(branch=tag,updates=3,sha256=sha256(parent.read_bytes()).hexdigest())
    spec=dict(mode="gen2",noise=2323,sigma=.12,sign=1)
    row=dict(c,branch=tag,train_parent=start,parent_source=tag,robust=spec,
             train_budget=11520,train_block=0,split="train",stratum="load_arm",
             credit_version=2,credit_mode="same_tick")
    initialize([row],tmp_path,parent)
    validate(row)
    assert contract(row).name=="random"
    for changes in (dict(branch="nom226101"),dict(credit_mode=None),
                    dict(train_budget=11519),dict(ablate="off"),dict(split="A"),
                    dict(gen2_screen="base"),dict(parent_source="dr226102"),
                    dict(train_parent=dict(start,sha256="0"*64))):
        with pytest.raises(ValueError):
            validate(dict(row,**changes))
    (tmp_path/"parent.npz").write_bytes(b"bad")
    with pytest.raises(ValueError,match="parent"):
        validate(row)
