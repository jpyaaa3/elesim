import numpy as np
import pytest
from elesim_pilot.mobile_manipulation.base_executor import BaseExecutor
from elesim_pilot.mobile_manipulation.contracts import Settings
from workbench.research.debug.profile_mobile_base import make_executor


def test_recorded_parking_registers_real_motion_to_map_and_keeps_occupied_cells(tmp_path):
    from workbench.research.debug.profile_mobile_base import RecordedParkingScene
    path=np.array([[.1,.2,np.pi/2],[.1,.4,np.pi/2]])
    geom=tmp_path/'geometry.npz'
    np.savez(geom,path=path,home_q=np.zeros(4),resolution=.1,max_cells=100,
        origin=[-.05,-.05],assume_flat_floor=True,window=[[0,0],[10,10]],
        free=[],blocked=[[1,5]],footprint=[[0.,0.]])
    replay=RecordedParkingScene(geom)
    np.testing.assert_allclose(replay.pose(np.array([12.,-3.,0.])),path[0])
    np.testing.assert_allclose(replay.pose(np.array([12.2,-3.,0.])),path[1])
    assert not replay.clear(path[1],np.array([.1,.6,np.pi/2]))
    with pytest.raises(ValueError,match='fails planner clearance'):
        replay.verified_pivot(dict(grasp_pivot_pose=[.1,.6,np.pi/2],base_clearance_m=.01))


@pytest.mark.parametrize('pose',[[0.,0.,0.],[.22,.01,.001],[.222,.01,0.],[.22,.01,.02],[0.,0.,3.14]])
def test_isolated_probe_uses_the_actual_walk_stop_level_executor(pose):
    now = [0.]
    settings=Settings();goal=np.array([.222,.01,0.]);reach=.5
    probe=make_executor(dict(settings=settings.__dict__,home_q=[0.,0.,0.,0.],target_reach_m=reach),goal,pose,lambda:now[0])
    assert isinstance(probe,BaseExecutor)
    command,done=probe.step(pose,0.,0.,lambda *a:True,posture_ready=False)
    assert not done and np.isfinite(command).all()
    if np.linalg.norm(goal[:2]-pose[:2])<=.035 and abs(pose[2])<=.085:
        assert probe.stage=='braking' and not command.any()
    elif abs(pose[2])>np.pi/2:
        assert probe.stage == 'brake_before_turn' and not command.any()
        command, done = probe.step(pose, 0., 0., lambda *a: True, posture_ready=True)
        assert not done and not command.any()
        now[0] += settings.settle_s + .01
        command, done = probe.step(pose, 0., 0., lambda *a: True, posture_ready=True)
        assert probe.stage == 'turn_before_translation'
        assert not done and not command[:2].any() and command[2]<0
    else:assert probe.stage=='approach' and command.any()


@pytest.mark.parametrize('suffix',['.run.json','.summary.json','.state.jsonl','.profile.jsonl'])
def test_existing_probe_output_prevents_a_duplicate_physics_run(monkeypatch,tmp_path,capsys,suffix):
    from workbench.research.debug import profile_mobile_base
    result=tmp_path/('case'+suffix);result.write_text('{"already_finished":true}')
    monkeypatch.setattr('sys.argv',['probe','--case','unused.json','--config','unused.yaml',
        '--model-bundle','unused','--output',str(tmp_path/'case')])
    with pytest.raises(SystemExit) as error:profile_mobile_base.main()
    assert error.value.code==2 and 'output already exists' in capsys.readouterr().err
    assert result.read_text()=='{"already_finished":true}'
