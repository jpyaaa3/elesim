"""Workspace visibility, sizing and video focus without a runtime participant."""
from types import SimpleNamespace as NS

import imgui
import numpy as np
import pytest

from elesim_ui import control_panel, sim_view, workspace
from elesim_ui.sim_view import SimView, _pip_rect
from workbench.tools.ui_preview import preview_panel


@pytest.fixture
def ui_context():
    context = imgui.create_context()
    io = imgui.get_io()
    io.ini_file_name = None
    io.delta_time = 1/30
    io.fonts.get_tex_data_as_rgba32()
    yield io
    imgui.destroy_context(context)


@pytest.mark.parametrize('size', [(1920,1080), (1920,1200), (1366,768), (1280,800), (800,600), (640,480)])
@pytest.mark.parametrize('tab', ['Visual Servoing', 'Manual', 'Status'])
def test_only_selected_work_controls_draw_and_camera_stays_in_window(monkeypatch, ui_context, size, tab):
    panel, cache = preview_panel()
    panel._sim_view = None
    panel._workspace_tab_request = tab
    calls, regions = [], []
    monkeypatch.setattr(workspace, '_TABS', {
        name: (lambda _panel, name=name: calls.append(name),) for name in workspace._TABS})

    def camera():
        position = imgui.get_cursor_screen_pos()
        available = imgui.get_content_region_available()
        regions.append((position.x, position.y, available.x, available.y))

    panel._draw_camera_contents = camera
    ui_context.display_size = size
    before = list(cache.requests)
    for _ in range(4):
        imgui.new_frame()
        panel._draw_controls_window()
        imgui.render()
    # ImGui applies SET_SELECTED after registering the new tab on its first frame.
    assert len(calls) == 4 and calls[-3:] == [tab]*3
    x, y, width, height = regions[-1]
    assert 0 <= x < size[0] and 0 <= y < size[1]
    assert width > 100 and height > 50
    assert x+width <= size[0] and y+height <= size[1]
    assert cache.requests == before  # Viewing a tab never starts a workflow.


def test_hidden_manual_pad_releases_velocity_once_and_final_slider_draft():
    panel, cache = preview_panel()
    panel._go2_was_active = True
    panel.update_control_u_draft({'s1': 12.})
    before = len(cache.requests)
    workspace.release_manual_input(panel)
    workspace.release_manual_input(panel)
    requests = [request[0] for request in cache.requests[before:]]
    assert [request[1] for request in requests] == ['send_go2_velocity', 'apply_partial_control_u']
    assert cache.requests[before][1] == dict(vx=0., vy=0., wz=0.)
    assert requests[1][2:] == ({'s1': 12.},)
    assert panel._go2_respawn_blocked and not panel._go2_was_active
    assert not panel._control_u_dragging and not panel._control_u_dirty


def test_mock_ui_poll_dispatches_local_rejection_and_bounds_request_history():
    panel, cache = preview_panel()
    errors = []
    panel.service.object_scan_async('start_object_scan', 'target', 8,
        on_result=lambda _: pytest.fail('mock started a real scan'), on_error=errors.append)
    panel.service.poll()
    panel.service.poll()
    assert errors == ['UI preview: no runtime is connected.']
    assert not panel.service.object_scan['active']
    for _ in range(300):
        panel.state.visual_target_uv_u = .1
    assert len(cache.requests) == 256
    panel.service.close()


@pytest.mark.parametrize('size', [(1920,1080),(1920,1200),(1366,768),(1280,800),(800,600),(640,480)])
@pytest.mark.parametrize('scenario', ['offline','ready','scanning','reconstructed','failed','robot','paused'])
def test_all_workflow_steps_render_without_emitting_commands(ui_context,size,scenario):
    panel, cache = preview_panel(scenario=scenario)
    panel._sim_view._draw_stream = lambda *a,**k:None
    panel._draw_camera_contents = lambda:None
    ui_context.display_size = size
    for step in range(4):
        panel.servoing.step = step
        for _ in range(2):
            imgui.new_frame()
            panel._draw_controls_window()
            imgui.render()
    assert cache.requests == []


@pytest.mark.parametrize('scenario',['offline','ready','scanning','reconstructed','failed','robot','paused'])
@pytest.mark.parametrize('tab',['Manual','Status'])
def test_mock_scenarios_support_real_auxiliary_panels_without_dispatch(ui_context,scenario,tab):
    panel,cache = preview_panel(scenario=scenario)
    panel._draw_camera_contents = lambda:None
    panel._host_state = panel.service.current_host_state()
    panel._workspace_tab_request = tab
    ui_context.display_size = 1280,800
    for _ in range(4):
        imgui.new_frame()
        panel._draw_controls_window()
        imgui.render()
    assert cache.requests == []


@pytest.mark.parametrize('scenario',['ready','paused'])
def test_real_button_click_navigates_then_submits_exactly_one_intent(monkeypatch,ui_context,scenario):
    panel, cache = preview_panel(scenario=scenario)
    panel._draw_camera_contents = lambda:None
    ui_context.display_size = 1280,800
    rectangles = {}
    button = imgui.button
    def record(label,*args,**kwargs):
        result = button(label,*args,**kwargs)
        a,b = imgui.get_item_rect_min(),imgui.get_item_rect_max()
        rectangles[label] = ((a.x+b.x)/2,(a.y+b.y)/2)
        return result
    monkeypatch.setattr(imgui,'button',record)
    def frame():
        imgui.new_frame()
        panel._draw_controls_window()
        imgui.render()
    def click(label):
        ui_context.mouse_pos = rectangles[label]
        ui_context.mouse_down[0] = True
        frame()
        ui_context.mouse_down[0] = False
        frame()
    frame(); frame()
    if scenario == 'ready':
        click('2  Scan##vs-step-1')
        assert panel.servoing.step == 1 and not cache.requests
        frame()
        click(next(label for label in rectangles if label.endswith('##vs-scan')))
        assert [request[0][1] for request in cache.requests] == ['start_object_scan']
    else:
        click('Resume Sim##vs-resume_sim')
        assert cache.requests == [('resume',None)]
    for _ in range(5):
        frame()
    assert len(cache.requests) == 1


def test_stage_navigation_stays_visible_while_workflow_body_scrolls(monkeypatch,ui_context):
    from elesim_ui.panels import visual_servoing
    panel, cache = preview_panel(scenario='reconstructed')
    panel._draw_camera_contents = lambda:None
    ui_context.display_size = 1280,800
    ui_context.mouse_pos = 200,350
    positions, scrolls = [],[]
    button = imgui.button
    def record(label,*args,**kwargs):
        result = button(label,*args,**kwargs)
        if label.endswith('vs-step-0'):
            positions.append(imgui.get_item_rect_min().y)
        return result
    def body(*_):
        scrolls.append(imgui.get_scroll_y())
        for i in range(100):
            imgui.text('Detailed reconstruction row '+str(i))
    monkeypatch.setattr(imgui,'button',record)
    monkeypatch.setattr(visual_servoing,'_reconstruction',body)
    for index in range(7):
        if index == 4:
            ui_context.mouse_wheel = -5.
        imgui.new_frame()
        panel._draw_controls_window()
        imgui.render()
    assert max(scrolls)>0 and len(set(positions[-4:])) == 1
    assert not cache.requests


def test_interactive_mock_selects_glx_before_loading_ui_on_wslg(monkeypatch):
    from workbench.tools import ui_preview
    import os
    seen = []
    monkeypatch.setattr(ui_preview.sys, 'argv', ['ui_preview', '--interactive'])
    monkeypatch.setattr(ui_preview.sys, 'path', list(ui_preview.sys.path))
    monkeypatch.setattr(ui_preview.sys, 'platform', 'linux')
    monkeypatch.setenv('DISPLAY', ':0')
    monkeypatch.setenv('WAYLAND_DISPLAY', 'wayland-0')
    monkeypatch.setenv('PYOPENGL_PLATFORM', 'egl')
    monkeypatch.setattr(ui_preview, 'interactive', lambda *args: seen.append(os.environ['PYOPENGL_PLATFORM']))
    ui_preview.main()
    assert seen == ['glx']


def test_tab_bar_stays_visible_while_workflow_controls_scroll(monkeypatch, ui_context):
    panel, _ = preview_panel()
    panel._sim_view = None
    panel._workspace_tab_request = 'Visual Servoing'
    panel._draw_camera_contents = lambda: None
    tab_y, scroll_y = [], []
    begin_tab = imgui.begin_tab_item

    def tab(*args, **kwargs):
        result = begin_tab(*args, **kwargs)
        if args[0] == 'Visual Servoing':
            tab_y.append(imgui.get_item_rect_min().y)
        return result

    def long_controls(_panel):
        scroll_y.append(imgui.get_scroll_y())
        for row in range(100):
            imgui.text('Workflow setting '+str(row))

    monkeypatch.setattr(workspace.imgui, 'begin_tab_item', tab)
    monkeypatch.setattr(workspace, '_TABS', {'Visual Servoing':(long_controls,), 'Manual':(), 'Status':()})
    ui_context.display_size = 1280, 800
    ui_context.mouse_pos = 200, 300
    for index in range(7):
        if index == 4:
            ui_context.mouse_wheel = -5.
        imgui.new_frame()
        panel._draw_controls_window()
        imgui.render()
    assert max(scroll_y) > 0
    assert len(set(tab_y[-4:])) == 1


def test_scale_changes_text_without_resizing_native_window(monkeypatch, ui_context):
    panel, _ = preview_panel()
    panel._glfw_window = object()
    monkeypatch.setattr(control_panel.glfw, 'set_window_size', lambda *_: pytest.fail('window resized'))
    panel.set_ui_resolution_scale(.8)
    assert panel.ui_resolution_scale() == .8
    assert ui_context.font_global_scale == pytest.approx(.8)


def test_camera_window_is_created_only_on_explicit_detach_and_reused(monkeypatch):
    panel, _ = preview_panel()
    assert panel._camera_window is None and not panel._camera_visible
    events = []
    panel._create_camera_window = lambda: (events.append('create'), setattr(panel, '_camera_window', 'camera'))
    for name in ('show_window', 'focus_window', 'hide_window', 'set_window_should_close'):
        monkeypatch.setattr(control_panel.glfw, name, lambda *args, name=name: events.append(name))
    panel._show_camera_window()
    panel._hide_camera_window()
    assert not panel._camera_visible
    panel._show_camera_window()
    assert panel._camera_visible and events.count('create') == 1


def test_failed_detach_keeps_embedded_video_and_restores_context(monkeypatch, ui_context):
    panel, _ = preview_panel()
    panel._glfw_window = 'main'
    current, switches = imgui.get_current_context(), []
    monkeypatch.setattr(control_panel.glfw, 'window_hint', lambda *_: None)
    monkeypatch.setattr(control_panel.glfw, 'create_window', lambda *_: None)
    monkeypatch.setattr(control_panel.glfw, 'make_context_current', switches.append)
    panel._show_camera_window()
    assert not panel._camera_visible and panel._camera_window is None
    assert imgui.get_current_context() == current
    assert switches == ['main']
    assert panel._workspace_error


def test_detach_initializes_its_context_and_restores_main(monkeypatch, ui_context):
    panel, _ = preview_panel()
    panel._glfw_window = 'main'
    main, fonts = imgui.get_current_context(), []
    for name in ('window_hint', 'set_window_size_limits', 'make_context_current',
                 'swap_interval', 'show_window', 'focus_window'):
        monkeypatch.setattr(control_panel.glfw, name, lambda *_: None)
    monkeypatch.setattr(control_panel.glfw, 'create_window', lambda *_: 'camera')
    icons = []
    monkeypatch.setattr(control_panel, 'set_window_icon', icons.append)
    monkeypatch.setattr(control_panel, 'GlfwRenderer', lambda _: NS(shutdown=lambda: None))
    panel._install_ui_font = lambda **kwargs: fonts.append((imgui.get_current_context(), kwargs))
    panel._install_ui_style = lambda: None
    panel._install_respawn_shortcut = lambda *_: None
    panel._show_camera_window()
    try:
        assert panel._camera_visible
        assert icons == ['camera']
        assert panel._camera_imgui_context != main
        assert fonts == [(panel._camera_imgui_context, dict(install_header=False))]
        assert imgui.get_current_context() == main
    finally:
        imgui.destroy_context(panel._camera_imgui_context)
        imgui.set_current_context(main)


def test_detached_video_is_not_drawn_again_in_main_workspace(ui_context):
    panel, _ = preview_panel()
    drawn = []
    panel._workspace_controls_visible = False
    panel._camera_visible = True
    panel._draw_camera_contents = lambda: drawn.append('video')
    ui_context.display_size = 1280, 800
    for detached in (True, False):
        panel._camera_visible = detached
        imgui.new_frame()
        panel._draw_controls_window()
        imgui.render()
        assert drawn == ([] if detached else ['video'])


@pytest.mark.parametrize('streams', [
    ('observer', 'hand_eye_preview'), ('observer',), ('hand_eye_preview',),
])
def test_video_layout_keeps_observer_main_and_hand_eye_inset(monkeypatch, ui_context, streams):
    session = NS(snapshot=NS(last_error='', connected_streams=streams))
    view = SimView(session)
    drawn, inset = [], []
    view._draw_stream = lambda name, **kwargs: (drawn.append((name,kwargs['connected'])), (20.,30.,600.,450.))
    view._draw_pip = lambda rect, **kwargs: inset.append((kwargs['stream'],kwargs['connected']))
    monkeypatch.setattr(imgui, 'combo',lambda *a, **kw: pytest.fail('Sim layout selector must be removed'))
    ui_context.display_size = 1000, 700
    imgui.new_frame()
    imgui.begin('video')
    view.draw()
    imgui.end()
    imgui.render()
    assert view.session is session
    assert drawn == [('observer','observer' in streams)]
    assert inset == [('hand_eye_preview','hand_eye_preview' in streams)]


def test_missing_primary_track_still_draws_secondary(ui_context):
    view = SimView(NS(snapshot=NS(last_error='', connected_streams=('hand_eye_preview',))))
    drawn = []
    view._draw_stream = lambda name, **kwargs: (drawn.append(name), None)
    ui_context.display_size = 1000, 700
    imgui.new_frame()
    imgui.begin('video')
    view.draw()
    imgui.end()
    imgui.render()
    assert drawn == ['observer', 'hand_eye_preview']


def test_inset_does_not_forward_pointer_gestures_to_observer(monkeypatch, ui_context):
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    view = SimView(NS(frame=lambda _: frame))
    gestures = []
    monkeypatch.setattr(sim_view, 'GL', object())
    view._upload = lambda *args, **kwargs: 1
    view._handle_observer_input = lambda **kwargs: gestures.append(kwargs)
    ui_context.display_size = 1000, 700

    def draw():
        imgui.new_frame()
        imgui.set_next_window_position(0, 0, imgui.ALWAYS)
        imgui.set_next_window_size(900, 650, imgui.ALWAYS)
        imgui.begin('video')
        _, rect = view._draw_stream('observer', width=600, max_height=450, connected=True,
                                    pip_stream='hand_eye_preview')
        imgui.end()
        imgui.render()
        return rect

    draw()
    rect = draw()
    ui_context.mouse_pos = rect[0]+10, rect[1]+10
    draw()
    assert gestures
    gestures.clear()
    x0, y0, x1, y1 = _pip_rect(rect, source_aspect=4/3)
    ui_context.mouse_pos = (x0+x1)*.5, (y0+y1)*.5
    draw()
    assert not gestures


def test_manual_roll_drag_and_home_click_emit_operator_intents(ui_context, monkeypatch):
    from elesim_ui.panels.control_4dof import draw_control_4dof_panel
    panel, cache = preview_panel(scenario='ready')
    panel._host_state = panel.service.current_host_state()
    ui_context.display_size = (1280, 800)
    positions = {}

    def observe(original):
        def widget(label, *args, **kwargs):
            result = original(label, *args, **kwargs)
            left, right = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            positions[label] = (left.x, right.x, (left.y+right.y)/2)
            return result
        return widget

    monkeypatch.setattr(imgui, 'button', observe(imgui.button))
    monkeypatch.setattr(imgui, 'slider_float', observe(imgui.slider_float))

    def frame():
        imgui.new_frame()
        imgui.set_next_window_position(0, 0)
        imgui.set_next_window_size(800, 700)
        imgui.begin('Manual arm input')
        draw_control_4dof_panel(panel)
        imgui.end()
        imgui.render()

    frame()
    frame()
    key = next(k for k in positions if k.lower().startswith('##roll') and 'slider' in k)
    x1, x2, y = positions[key]
    ui_context.mouse_pos = (x1+5, y)
    ui_context.mouse_down[0] = True
    frame()
    ui_context.mouse_pos = (x2-5, y)
    frame()
    ui_context.mouse_down[0] = False
    frame()
    x1, x2, y = positions['Home']
    ui_context.mouse_pos = ((x1+x2)/2, y)
    ui_context.mouse_down[0] = True
    frame()
    ui_context.mouse_down[0] = False
    frame()
    names = [call[0][1] for call in cache.requests]
    assert names[-1] == 'home_controls' and 'apply_partial_control_u' in names[:-1]


@pytest.mark.parametrize("keypad", [False, True])
@pytest.mark.parametrize("number,axis", list(enumerate(("linear", "roll", "s1", "s2"), 1)))
def test_manual_slider_keyboard_selection_and_repeat(ui_context, monkeypatch, number, axis, keypad):
    import glfw
    from elesim_ui.panels import control_4dof
    from elesim_ui.theme import TOGGLE_YELLOW

    panel, _ = preview_panel(scenario="ready")
    panel._host_state = panel.service.current_host_state()
    panel._glfw_window = object()
    ui_context.display_size = (1280, 800)
    sent, yellow = [], []
    now = [0.]
    focused = [True]
    monkeypatch.setattr(glfw, "get_window_attrib", lambda *_: focused[0])
    monkeypatch.setattr(imgui, "get_time", lambda: now[0])
    monkeypatch.setattr(panel.service, "apply_partial_control_u", sent.append)
    slider = imgui.slider_float

    def observe(label, *args, **kwargs):
        color = imgui.get_style().colors[imgui.COLOR_SLIDER_GRAB]
        if tuple(color)[:3] == pytest.approx(TOGGLE_YELLOW):
            yellow.append(label)
        return slider(label, *args, **kwargs)

    monkeypatch.setattr(imgui, "slider_float", observe)

    def frame(at, *keys):
        now[0] = at
        yellow.clear()
        for key in (glfw.KEY_1, glfw.KEY_2, glfw.KEY_3, glfw.KEY_4, glfw.KEY_LEFT, glfw.KEY_RIGHT,
                    glfw.KEY_KP_1, glfw.KEY_KP_2, glfw.KEY_KP_3, glfw.KEY_KP_4):
            ui_context.keys_down[key] = key in keys
        imgui.new_frame()
        imgui.set_next_window_size(800, 700)
        imgui.begin("Keyboard sliders")
        control_4dof.draw_control_4dof_panel(panel)
        imgui.end()
        imgui.render()

    key = (glfw.KEY_KP_1 if keypad else glfw.KEY_1) + number - 1
    if keypad:
        frame(0, key, glfw.KEY_RIGHT)
        assert not yellow and not sent
        panel._num_lock_on = True
    frame(0, key)
    assert yellow == [f"##{axis}_slider"]
    assert not sent
    frame(1, key, glfw.KEY_RIGHT)
    frame(1.299, key, glfw.KEY_RIGHT)
    assert sent == [{axis: 1.}]
    frame(1.30, key, glfw.KEY_RIGHT)
    frame(1.349, key, glfw.KEY_RIGHT)
    frame(1.35, key, glfw.KEY_RIGHT)
    assert sent[-2:] == [{axis: 2.}, {axis: 3.}]
    frame(1.4, key, glfw.KEY_LEFT)
    assert sent[-1] == {axis: 2.}
    frame(1.5, glfw.KEY_LEFT)
    assert not yellow
    frame(1.6, key, glfw.KEY_LEFT, glfw.KEY_RIGHT)
    frame(1.7, glfw.KEY_1, glfw.KEY_2, glfw.KEY_RIGHT)
    focused[0] = False
    frame(1.8, key, glfw.KEY_RIGHT)
    focused[0] = True
    panel.state.set_controls_locked(True)
    frame(1.9, key, glfw.KEY_RIGHT)
    assert not yellow
    assert len(sent) == 4
    panel.state.set_controls_locked(False)
    panel._offset_editing = True
    frame(2., key, glfw.KEY_RIGHT)
    assert not yellow and len(sent) == 4
    panel._offset_editing = False
    frame(2.1, key, glfw.KEY_LEFT)
    frame(2.2, key)
    frame(2.3, key, glfw.KEY_LEFT)
    frame(2.4, key)
    frame(2.5, key, glfw.KEY_LEFT)
    assert sent[4:] == [{axis: 1.}, {axis: 0.}]


@pytest.mark.parametrize("tab,visible", [
    ("Visual Servoing", True), ("Status", True), ("Manual", True), ("Manual", False),
])
def test_workspace_keyboard_control_without_manual_tab(ui_context, monkeypatch, tab, visible):
    import glfw
    from elesim_protocol import CAPABILITY_GO2_SIT

    panel, cache = preview_panel(scenario="ready")
    panel._host_state = panel.service.current_host_state()
    panel._glfw_window = object()
    panel._workspace_tab_request = panel._workspace_tab = tab
    panel._workspace_controls_visible = visible
    panel._draw_camera_contents = lambda: None
    cache.services.update(available_endpoints=[
        dict(endpoint_id="sim-preview", role="sim", capabilities=[CAPABILITY_GO2_SIT])])
    ui_context.display_size = (1280, 800)
    held = set()
    focused = True
    monkeypatch.setattr(glfw, "get_window_attrib", lambda *_: focused)
    monkeypatch.setattr(glfw, "get_key", lambda _, key: int(key in held))
    arm, velocities, poses = [], [], []
    monkeypatch.setattr(panel.service, "apply_partial_control_u", arm.append)
    monkeypatch.setattr(panel.service, "send_go2_velocity", lambda **kw: velocities.append(kw))
    monkeypatch.setattr(panel.service, "send_go2_sport_pose", lambda pose: poses.append(pose))

    def frame(*keys):
        held.clear()
        held.update(keys)
        for code in (glfw.KEY_KP_2, glfw.KEY_RIGHT):
            ui_context.keys_down[code] = code in held
        imgui.new_frame()
        panel._draw_controls_window()
        imgui.render()

    for _ in range(3):
        frame()
    assert panel._workspace_tab == tab
    assert not arm and not velocities and not poses
    panel._num_lock_on = True
    frame(glfw.KEY_KP_2, glfw.KEY_RIGHT)
    assert arm == [{"roll": 1.}]
    frame(glfw.KEY_LEFT_CONTROL, glfw.KEY_W)
    assert velocities == [dict(vx=0., vy=0., wz=0., shift="forward")]
    frame()
    assert velocities[-1] == dict(vx=0., vy=0., wz=0.)
    frame(glfw.KEY_C)
    frame(glfw.KEY_C)
    frame(glfw.KEY_Z)
    assert poses == ["stand_down", "sit_down"]
    frame(glfw.KEY_A)
    assert velocities[-1]["vy"] > 0
    focused = False
    frame(glfw.KEY_A, glfw.KEY_KP_2, glfw.KEY_RIGHT)
    assert velocities[-1] == dict(vx=0., vy=0., wz=0.)
    assert len(arm) == 1
