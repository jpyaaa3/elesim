import numpy as np
import pytest

from workbench.research.support.go2_gen2_phase_contact import _geometry, _opportunities, _site


def motion():
    rows = np.zeros((201, 59))
    rows[:45, [10, 13]] = 60.
    rows[45:, [11, 12]] = 60.
    return dict(rows=rows, arm_target=np.ones((200, 4)).cumsum(axis=0),
                arm_measured=np.ones((200, 12)).cumsum(axis=0),
                g2_motion=np.ones((200, 3)), arm_tracking_ok=True)


def test_window_requires_load_transfer_and_continuous_arm_tracking():
    z = motion()
    # The confirming contact at 46 must precede the exclusive pulse end.
    assert set(_opportunities(z, 160)) == {40, 44}
    z["arm_measured"][45, 2:7] = z["arm_measured"][44, 2:7]
    assert not _opportunities(z, 160)
    z = motion()
    z["rows"][44, 10:14] = 0.
    assert not _opportunities(z, 160)
    assert not _opportunities(motion(), 145)


def test_gripper_inertia_only():
    model = '<robot><link name="gripper_base"><inertial mass="2"/><collision/></link></robot>'
    assert _geometry(model) == _geometry(model.replace('"2"', '"3"'))
    assert _geometry(model) != _geometry(model.replace("collision", "visual"))


def test_site_requires_both_poses():
    class Mesh:
        frames = {"base": np.eye(4)}
        visible = True

        def sample(self, *args, **kwargs):
            return dict(link="base", point_local_m=[.08, .04, 0.], outward_local=[0., 1., 0.])

        def exposure(self, event):
            if not self.visible:
                raise ValueError("hidden")
            return dict(face=42)

    poses = dict(dr226101=Mesh(), dr226102=Mesh())
    event, hits = _site(poses, 40)
    assert set(hits) == set(poses)
    assert np.allclose(event.forces(4).sum(axis=0)*.01, [0., -.9, 0.])
    poses["dr226102"].visible = False
    with pytest.raises(ValueError, match="common exposed"):
        _site(poses, 40)
