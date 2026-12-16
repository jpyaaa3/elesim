"""Installed UI driver stays dependency-light and preserves typed telemetry."""
import json
from types import SimpleNamespace
from elesim_protocol import SimQ
from workbench.research.experiments.mobile_manipulation.installed_ui import plain
from workbench.tools.bench.catalog import source_closure


def test_ui_decoded_namespaces_and_canonical_q_can_be_saved_as_finite_json():
    state=SimpleNamespace(q=SimQ(-.12,0.,-.59,.59),rx_age_s=float('inf'),connected=True)
    decoded=json.loads(json.dumps(plain(state),allow_nan=False))
    assert decoded['q']['linear_m']==-.12
    assert decoded['rx_age_s'] is None and decoded['connected']


def test_installed_ui_probe_has_no_research_physics_or_truth_producer_dependency():
    files=source_closure('workbench.research.experiments.mobile_manipulation.installed_ui')
    assert {f.name for f in files}=={'__init__.py','installed_ui.py','installed_gui.py'}


def test_live_observer_replaces_the_points_without_altering_the_video_source():
    import numpy as np
    from workbench.research.experiments.mobile_manipulation.installed_gui import LiveObserver

    video = np.full((80,100,3), 20, dtype=np.uint8)
    session = SimpleNamespace(frame=lambda _:video, frame_version=lambda _:4)
    view = LiveObserver(session, [0,0,0,1,0,0,50])
    first = [1,.15,.09]
    second = [1,-.15,-.09]
    view.set_geometry([{'id':'target','points':[first]}])
    only_first = view.frame('observer')
    version = view.frame_version('observer')
    view.set_geometry([{'id':'target','points':[first,second]}])
    both = view.frame('observer')
    assert (both != video).any(axis=2).sum() > (only_first != video).any(axis=2).sum()
    assert view.frame_version('observer') != version

    view.set_geometry([{'id':'target','vertices':[[1,-.03,-.03],[1,.03,-.03],[1,0,.04]],
                        'triangles':[[0,1,2]]}])
    mesh = view.frame('observer')
    changed = (both != video).any(axis=2)
    assert np.array_equal(mesh[changed], video[changed])
    assert (mesh != video).any()
    assert view.frame('hand_eye_preview') is video
    assert (video == 20).all()


def test_ui_screenshot_round_trips_rgba_and_opengl_vertical_origin(tmp_path):
    import pytest
    av=pytest.importorskip('av')
    import numpy as np
    from workbench.research.experiments.mobile_manipulation.installed_gui import InstalledGui
    raw=np.zeros((8,12,4),np.uint8)
    raw[...,3]=255
    raw[:4,:,0]=255
    raw[4:,:,1]=255
    gui=InstalledGui.__new__(InstalledGui)
    gui.width,gui.height,gui.output=12,8,tmp_path
    gui.gl=SimpleNamespace(GL_RGBA=0x1908,GL_UNSIGNED_BYTE=0x1401,
        glReadPixels=lambda *args:raw.tobytes())
    gui.screenshot('codec')
    with av.open(str(tmp_path/'ui-codec.png')) as image:
        decoded=next(image.decode(video=0)).to_ndarray(format='rgba')
    np.testing.assert_array_equal(decoded,raw[::-1])


def test_failed_scan_cleanup_cannot_report_a_successful_ui_run():
    from workbench.research.experiments.mobile_manipulation.installed_ui import cancel_mobile_after_scan
    report={'accepted':True,'complete':True,'stage':'scan verified'}
    def failed():raise RuntimeError('cancel acknowledgement failed')
    cancel_mobile_after_scan(report,failed)
    assert not report['accepted'] and report['complete']
    assert report['stage']=='failed' and 'cancel acknowledgement failed' in report['cancel_error']


def test_successful_scan_cleanup_keeps_successful_ui_result():
    from workbench.research.experiments.mobile_manipulation.installed_ui import cancel_mobile_after_scan
    report={'accepted':True,'stage':'scan verified'};calls=[]
    cancel_mobile_after_scan(report,lambda:calls.append('cancelled'))
    assert report['accepted'] and calls==['cancelled'] and 'cancel_error' not in report


def test_required_see_and_adapointr_are_verified_from_actual_scan_status():
    from copy import deepcopy
    from workbench.research.experiments.mobile_manipulation.installed_ui import scan_result
    scan={'job_id':'new','phase':'completed','accepted_views':2,'selected_view_policies':['see'],
        'predicted_points':8192,'model_execution':{'models':{'completion':{
            'loaded':True,'applied':True,'backend':'upstream AdaPoinTr graph'}}}}
    assert scan_result(scan,'old',require_see=True,require_adapointr=True)==(True,'')
    fallback=deepcopy(scan);fallback['selected_view_policies']=['information']
    assert not scan_result(fallback,'old',require_see=True,require_adapointr=True)[0]
    fake=deepcopy(scan);fake['model_execution']['models']['completion']['backend']='passthrough'
    assert not scan_result(fake,'old',require_see=True,require_adapointr=True)[0]
    assert not scan_result(scan,'new',require_see=True,require_adapointr=True)[0]


def test_completed_mobile_task_requires_measured_hold_evidence():
    from workbench.research.experiments.mobile_manipulation.installed_ui import mobile_result

    assert not mobile_result({'phase':'completed'})[0]
    for seconds in (4.99, float('inf'), float('nan'), True, '5.0'):
        assert not mobile_result({'phase':'completed','hold_evaluation':{'success':True,'hold_s':seconds}})[0]
    assert mobile_result({'phase':'completed','hold_evaluation':{'success':True,'hold_s':5.}})==(True,'')


def test_mobile_terminal_rejects_cached_completion_after_restart():
    from workbench.research.experiments.mobile_manipulation.installed_ui import mobile_terminal

    old = [{'phase': 'acquire', 'time_s': 0.1}]
    fresh = [{'phase': 'acquire', 'time_s': 0.2}]
    phases = {'completed', 'failed'}
    assert not mobile_terminal({'phase': 'completed', 'events': old}, old, phases)
    assert not mobile_terminal({'phase': 'acquire', 'events': fresh}, old, phases)
    assert mobile_terminal({'phase': 'failed', 'events': fresh}, old, phases)


def test_initial_home_retry_accepts_guard_details_only_for_transient_errors():
    from workbench.research.experiments.mobile_manipulation.installed_ui import is_transient_initial_home_error

    assert is_transient_initial_home_error('Home base moved during execution (translation_mm=2.001)')
    assert is_transient_initial_home_error('manual arm check needs fresh Go2 body pose')
    assert not is_transient_initial_home_error('manual arm path blocked: floor')


def test_gui_action_retries_a_missed_click_even_after_admission_recovers():
    from workbench.research.experiments.mobile_manipulation.installed_ui import submit_gui_action
    controller=SimpleNamespace(_serial=0,reason=lambda action:'')
    clicks=[]
    def click(action, refresh):
        refresh()
        clicks.append({'action':action,'before_release':'Waiting for a fresh Pilot snapshot.'})
        if len(clicks)==2:controller._serial+=1
    gui=SimpleNamespace(click=click,clicks=clicks)
    waits=[]
    def wait(label, condition, timeout):
        assert condition()
        waits.append(label)
    submit_gui_action('plan_mobile',controller,gui,lambda:None,wait)
    assert controller._serial==1 and len(clicks)==2
    assert waits==['plan_mobile available','plan_mobile available after missed click']
