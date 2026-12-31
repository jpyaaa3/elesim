"""Host checks for the installed D100 motion observer. No Genesis or camera calls."""
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_live_replay as replay
from workbench.research.analysis.go2_compound_movie import MODEL, model_links
from workbench.research.analysis.go2_robust_acceptance_media import _timing
from workbench.research.analysis.go2_robust_acceptance_registry import fingerprint
from workbench.research.experiments import go2_robust_pivot_overlay as overlay


def example():
    names = model_links(MODEL)[::-1]
    base = names.index('base')
    pos = np.zeros((len(names),3),dtype=np.float32)
    q = np.tile(np.array([1.,0.,0.,0.],dtype=np.float32),(len(names),1))
    obj = np.array([100.,100.,.55],dtype=np.float32)
    target = SimpleNamespace(get_pos=lambda:obj,get_quat=lambda:q[0])
    scene = SimpleNamespace(mock_object_entities={overlay.CYLINDER:target},
                            _render_mock_snapshot={},sim_time_s=lambda dt:dt*scene.sim_step_count)
    recorder = object.__new__(overlay.Trace)
    recorder.pose_links = names
    recorder.app = SimpleNamespace(sim_scene=scene,params=SimpleNamespace(dt=.01))
    recorder.stream = io.StringIO()
    recorder.robot = SimpleNamespace(links=[SimpleNamespace(name=k) for k in names],
                                     get_links_pos=lambda:pos,get_links_quat=lambda:q,
                                     get_quat=lambda:q[base])
    recorder.previous = np.arange(12)
    setup = dict(links=names,pose_object=overlay.CYLINDER,pose_format=overlay.POSE_FORMAT,
                 shape=[4096,4,.02,12],enabled=True,sim_boot_id='boot')
    for tick in range(12):
        recorder.clock_reset = tick==3
        scene.sim_step_count = tick if tick<3 else tick-3
        pos[base,0] = .02*tick
        q[base] = [np.cos(.01*tick),0.,0.,np.sin(.01*tick)]
        if tick>=5:
            scene._render_mock_snapshot['asset_id'] = overlay.CYLINDER
            obj[:] = [.92,0.,.55+.01*(tick-5)]
        row = dict(tick=tick,cmd=[0.,0.,0.],request=None,output=0,calls=1,writes=1,
                   time=tick*.012,ms=2.,submits=0,accepted=0,rejected=0,source=-1)
        if tick==6:
            row['snapshot'] = dict(qpos=np.r_[pos[base],q[base]].tolist())
        recorder.emit(row)
    return setup,[json.loads(line) for line in recorder.stream.getvalue().splitlines()]


@pytest.mark.parametrize('fps',[25,100])
def test_live_observer_preserves_boot_to_terminal_motion_and_original_files(tmp_path,fps):
    setup,rows = example()
    tag = dict(case_id=replay.CASE,role='candidate',freeze='a'*64,plan_hash='b'*64,policy_sha256='c'*64)
    index = {}

    def save(key,*records):
        path = tmp_path/key
        path.write_text(''.join(json.dumps(r)+'\n' for r in records))
        index[key] = dict(path=key,sha256=fingerprint(path))

    save('report',dict(scan=dict(sim_boot_id='boot')))
    save('evidence',tag)
    save('placement',{})
    save('telemetry',{})
    setup.update(tag,sha={'evidence.json':index['evidence']['sha256']})
    save('trace',dict(setup=setup),*rows)
    doc = tmp_path/'index.json'
    doc.write_text(json.dumps(index))
    destination = tmp_path/'movie.npz'
    track = replay.convert(tmp_path,doc.name,fingerprint(doc),destination,fps)
    ticks = np.arange(0,len(rows),100//fps)
    assert track['ticks']==list(ticks) and track['sha256']==fingerprint(doc)
    assert _timing(track,np.arange(len(ticks)+1)/fps,len(rows)-1)['realtime']
    with np.load(destination,allow_pickle=False) as motion:
        xyz,rot,visible = replay.mesh_inputs(motion)
        assert list(motion['links'])==model_links(MODEL)
        assert motion['terminal_tick']==11 and list(motion['scene_reset_tick'])==[3]
        np.testing.assert_array_equal(motion['scene_step'],np.where(ticks<3,ticks,ticks-3))
        np.testing.assert_allclose(xyz[:,0,0],.02*ticks,atol=1.e-6)
        np.testing.assert_allclose(rot[:,0,1,0],np.sin(.02*ticks),atol=1.e-6)
        np.testing.assert_array_equal(visible,ticks>=5)
        np.testing.assert_allclose(xyz[visible,-1,2],.55+.01*(ticks[visible]-5),atol=1.e-6)
    for path in (destination,tmp_path/'trace'):
        with pytest.raises(FileExistsError):
            replay.convert(tmp_path,doc.name,fingerprint(doc),path,fps)
    assert all(fingerprint(tmp_path/key)==item['sha256'] for key,item in index.items())


@pytest.mark.parametrize('problem',['reorder','time','snapshot','heading','reset','truncate','gap'])
def test_non_displayed_ticks_are_still_checked(problem):
    setup,rows = example()
    if problem=='reorder':
        rows[7]['pose_sample'] = rows[6]['pose_sample']
    elif problem=='time':
        rows[7]['sim_time_s'] += .01
    elif problem=='snapshot':
        rows[6]['snapshot']['qpos'][0] += .04
    elif problem=='heading':
        rows[7]['base_yaw_rad'] += .02
    elif problem=='reset':
        rows[2]['cmd'][0] = .5
    elif problem=='truncate':
        rows[7]['pose_sample'] = rows[7]['pose_sample'][:-4]
    else:
        del rows[7]
    with pytest.raises(ValueError):
        replay.frames(setup,rows,model_links(MODEL),25)
