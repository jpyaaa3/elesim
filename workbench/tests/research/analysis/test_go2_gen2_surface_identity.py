"""A scene reflection changes the commands, arm roll and world map together."""
import pytest

from workbench.research.support.go2_gen2_stage_two_development import inventory, scene_id


def motion(sign=1):
    return dict(key="WQ" if sign == 1 else "WE", n=10, path="D2", arm_diagnostics=True,
                switch=[[6, [0., sign * .35, sign * .8]]],
                gen2_probe=dict(q=[[-.12, 0., -.6, .6], [-.119, sign * .01, -.6, .6]]))


def boundary(normal=(.6, .8), offset=.25, before=.65, after=.95):
    return dict(normal=list(normal), offset_m=offset, before=before, after=after)


@pytest.mark.parametrize(("case", "pin"), [
    (dict(key="WQ", n=432), "dfc45cad04caf80f3f2211c8240b9105d4ea406c4e736a6e4dd55706325c3a56"),
    (dict(key="WQ", n=4, mu=.97), "3755936a20a8da269ac6b1418a6e3ac235b39605aa29fb01221b1a31b2b7af8a"),
    (motion(), "5a2edf042f7607fef97b3c21601e54e3662a40f253d45b8708a298ed16c65d22"),
])
def test_previous_scene_digests(case, pin):
    assert scene_id(case) == pin


def test_arm_roll_command_and_world_surface_share_one_reflection():
    original = dict(motion(), gen2_surface=boundary())
    mirror = dict(motion(-1), gen2_surface=boundary((.6, -.8)))
    assert scene_id(original) == scene_id(mirror)
    assert len(inventory([
        original,
        dict(mirror, gen2_surface=original["gen2_surface"]),
        dict(mirror, gen2_probe=original["gen2_probe"]),
        dict(original, switch=mirror["switch"]),
    ])) == 4


def test_symmetric_motion_resolves_normal_tie_and_signed_zero():
    path = dict(key="W", n=300, path="D2", arm_diagnostics=True)
    assert scene_id(dict(path, gen2_surface=boundary((0, 1), 0))) == scene_id(
        dict(path, gen2_surface=boundary((-0., -1.), -0.)))
    assert scene_id(dict(motion(), gen2_surface=boundary((1, 0)))) == scene_id(
        dict(motion(-1), gen2_surface=boundary((1., -0.))))


def test_boundary_owns_its_after_value_even_at_exact_equality():
    # At (x, y) = (.5, 0), the reversed equation assigns the other material.
    variants = [boundary((1, 0), .5), boundary((-1, 0), -.5, .95, .65),
                boundary((1, 0), .5, .95, .65), boundary((1, 0), .500000001)]
    assert len(inventory(dict(motion(), gen2_surface=s) for s in variants)) == 4


def test_uniform_floor_ignores_boundary_and_preserves_the_nominal_identity():
    nominal = motion()
    flat = dict(motion(-1), gen2_surface=boundary(before=.8, after=.8))
    low = dict(motion(), gen2_surface=boundary(before=.65, after=.65))
    other = dict(motion(-1), gen2_surface=boundary((-1, 0), -.1, .65, .65))
    assert scene_id(nominal) == scene_id(flat)
    assert scene_id(low) == scene_id(other)
    assert scene_id(low) != scene_id(nominal)
