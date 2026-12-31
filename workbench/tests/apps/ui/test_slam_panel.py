"""Map presentation and snapshot-bound operator requests without a live endpoint."""
from types import SimpleNamespace

import imgui
import pytest

from elesim_ui.panels.slam import SlamPanel, _geometry, _path_edges, _references, draw_slam_panel
from workbench.tools.ui_preview import preview_panel


def _panel(phase="idle"):
    panel, cache = preview_panel(scenario="ready")
    panel._draw_camera_contents = lambda: None
    panel._workspace_tab_request = "SLAM"
    cache.services["slam_status"] = dict(
        phase=phase, modes=["rgbd", "stereo"], mode="rgbd",
        source="sim-preview", boot="boot-preview", revision=2, age_s=.04, latency_ms=37.,
        heading_reference="initial_body", level="unverified",
        pose=[.4, .2, .35, -.3], camera_pose=[.7, .1, .8, .25], camera_hfov_rad=1.15,
        path=[[0., 0., .3], [.4, .2, .35]], points=[[1., 1., .1, 120, 60, 52]],
        scene_reference="room/bundle/scene.json", scene_revision="c" * 64)
    return panel, cache


def test_tab_renders_all_phases_and_offline_map_without_submitting():
    context = imgui.create_context()
    try:
        io = imgui.get_io()
        io.ini_file_name = None
        io.fonts.get_tex_data_as_rgba32()
        io.delta_time = .03
        panel, cache = _panel()
        for width, height in [(640, 480), (1280, 800)]:
            io.display_size = width, height
            for phase in ("idle", "tracking", "paused", "lost", "optimizing", "ready",
                          "exporting", "exported", "failed"):
                cache.services["slam_status"]["phase"] = phase
                cache.status.pilot_online = phase != "failed"
                imgui.new_frame()
                panel._draw_controls_window()
                imgui.render()
        assert panel._workspace_tab == "SLAM"
        assert not cache.requests
    finally:
        imgui.destroy_context(context)


def test_start_mode_gating_late_ack_and_no_torque_dependency():
    panel, cache = _panel()
    cache.services["has_client"] = False
    cache.services["current_host_state"].torque_enabled = False
    c = SlamPanel(panel)
    state = c.refresh()
    assert c.mode == "rgbd"
    c.mode = "lidar"
    assert c.blocked(state, "start")
    assert not c.perform("start")
    assert c.perform("start") and not c.perform("start")
    assert cache.requests[0][0] == ("service_call", "start_slam", "rgbd")
    cache.services["available_endpoints"][0]["instance_id"] = "new-boot"
    c.refresh()
    cache.requests[0][1]["on_error"]("late reply")
    assert not c.error and not c.perform("start")
    assert len(cache.requests) == 1


def test_fresh_source_prefers_lidar_but_respects_selection_within_boot():
    panel, cache = _panel()
    controller = SlamPanel(panel)
    controller.refresh()
    assert controller.mode == "rgbd"
    cache.services["available_endpoints"][0]["instance_id"] = "new-boot"
    controller.refresh()
    assert controller.mode == "auto"
    status = cache.services["slam_status"]
    status.update(boot="new-boot", modes=["lidar", "rgbd", "stereo"])
    controller.refresh()
    assert controller.mode == "lidar"
    controller.mode = "stereo"
    controller.refresh()
    assert controller.mode == "stereo" and not cache.requests


@pytest.fixture
def render_slam(monkeypatch):
    """Render the real tab, clicking only the opt-in repeat checkbox."""
    context = imgui.create_context()
    try:
        io = imgui.get_io()
        io.ini_file_name = None
        io.fonts.get_tex_data_as_rgba32()
        io.delta_time = .03
        io.display_size = 1280, 800
        checkbox = imgui.checkbox
        boxes, text = [], []

        def click(label, value):
            if label.startswith("Require 3 frames"):
                boxes.append(value)
                return True, not value
            return checkbox(label, value)

        monkeypatch.setattr(imgui, "checkbox", click)
        monkeypatch.setattr(imgui, "text_wrapped", text.append)

        def draw(panel):
            boxes.clear()
            text.clear()
            imgui.new_frame()
            imgui.begin("SLAM test")
            try:
                draw_slam_panel(panel)
            finally:
                imgui.end()
                imgui.render()
            return boxes.copy(), "\n".join(text)

        yield draw
    finally:
        imgui.destroy_context(context)


def test_supported_repeat_checkbox_is_opt_in_and_reset_on_boot_change(render_slam):
    panel, cache = _panel()
    cache.services["slam_status"]["support_options"] = [1, 3]
    boxes, text = render_slam(panel)
    assert boxes == [False] and "only once or twice" in text
    controller = panel._slam_panel
    assert controller.require_repeats and not cache.requests
    assert controller.perform("start")
    args, callbacks = cache.requests.pop()
    assert args == ("service_call", "start_slam", "rgbd", 3)
    callbacks["on_result"](True)
    cache.services["available_endpoints"][0]["instance_id"] = "another-boot"
    cache.services["slam_status"]["boot"] = "another-boot"
    controller.refresh()
    assert not controller.require_repeats and controller.perform("start")
    assert cache.requests[-1][0] == ("service_call", "start_slam", "rgbd")


def test_auto_requires_advertisement_and_keeps_reason_during_tracking(render_slam):
    panel, cache = _panel()
    state = cache.services["slam_status"]
    state.update(modes=["auto", "lidar", "rgbd"])
    assert "checks LiDAR first" in render_slam(panel)[1]
    assert panel._slam_panel.perform("start")
    assert cache.requests.pop()[0] == ("service_call", "start_slam", "auto")
    state.update(phase="tracking", requested_mode="auto", mode="rgbd", reason="",
                 selection_reason="LiDAR skipped (degenerate LiDAR geometry)")
    text = render_slam(panel)[1]
    assert "ZED RGB-D" in text and "degenerate LiDAR geometry" in text
    assert not cache.requests


@pytest.mark.parametrize("modes,default", [(["auto", "lidar"], "auto"), (["lidar", "rgbd"], "lidar"),
                                           ([], "auto")])
def test_inspection_requires_explicit_choice_and_current_offer(render_slam, monkeypatch, modes, default):
    panel, cache = _panel()
    status = cache.services["slam_status"]
    status["modes"] = modes
    clicks = []
    button = imgui.button

    def click(label, *args):
        if "wrist RGB-D inspection" in label:
            clicks.append(label)
            return True
        return button(label, *args)

    monkeypatch.setattr(imgui, "button", click)
    render_slam(panel)
    controller = panel._slam_panel
    assert not clicks and controller.mode == default
    status["modes"] = ["lidar_inspection", *modes]
    controller.context = None
    controller.refresh()
    assert controller.mode == default
    if not modes:
        assert not controller.perform("start")
    text = render_slam(panel)[1]
    assert len(clicks) == 1 and controller.mode == "lidar_inspection" and not cache.requests
    assert "inside a duct" in text and "display only" in text and "collisions use LiDAR" in text
    assert controller.perform("start")
    args, callbacks = cache.requests.pop()
    assert args == ("service_call", "start_slam", "lidar_inspection")
    callbacks["on_result"](True)
    status["modes"] = modes
    assert not controller.perform("start") and not cache.requests
    assert controller.mode == default


def test_inspection_icp_and_repeated_scan_options(render_slam, monkeypatch):
    panel, cache = _panel()
    state = cache.services["slam_status"]
    state.update(modes=["lidar", "lidar_inspection"], support_options=[1, 3],
                 icp_point_options=[6000, 3072, 1536])
    controller = panel._slam_panel = SlamPanel(panel)
    controller.refresh()
    controller.mode = "lidar_inspection"
    monkeypatch.setattr(imgui, "combo", lambda *_: (True, 1))
    render_slam(panel)
    assert controller.perform("start")
    assert cache.requests.pop()[0] == ("service_call", "start_slam", "lidar_inspection", 3, 3072)


def test_inspection_reports_recording_and_optional_visual_result_separately(render_slam):
    panel, cache = _panel("tracking")
    state = cache.services["slam_status"]
    state.update(modes=["lidar", "lidar_inspection"], mode="lidar", requested_mode="lidar_inspection",
                 icp_points=3072, inspection_frames=0, inspection_faces=1100)
    text = render_slam(panel)[1]
    assert "LiDAR ICP limit 3,072" in text and "Depth frames recorded 0" in text
    assert "exported visual mesh" in text and "1,100 faces" not in text
    state.update(phase="exported", inspection_frames=21)
    text = render_slam(panel)[1]
    assert "Depth frames recorded 21" in text and "display only (1,100 faces)" in text
    state.update(inspection_faces=0, inspection_reason="Too few depth observations")
    text = render_slam(panel)[1]
    assert "No wrist mesh was added" in text and "Too few depth observations" in text
    state.update(phase="failed", inspection_reason="Depth capture failed")
    assert "Depth capture failed" in render_slam(panel)[1]
    state.update(requested_mode="lidar", phase="tracking")
    text = render_slam(panel)[1]
    assert "Depth capture failed" not in text and "Wrist RGB-D inspection" not in text
    assert not cache.requests


@pytest.mark.parametrize("invalid", [None, True, -1, 4., 10**18])
def test_unavailable_inspection_data_never_claims_success_or_zero(render_slam, invalid):
    panel, cache = _panel("exported")
    cache.services["slam_status"].update(modes=["lidar", "lidar_inspection"], mode="lidar",
                                         requested_mode="lidar_inspection", inspection_frames=invalid,
                                         inspection_faces=invalid, inspection_reason="x" * 300)
    text = render_slam(panel)[1]
    assert "Depth frames recorded" not in text and "Wrist mesh export status unavailable" in text
    assert "x" * 256 in text and "x" * 257 not in text
    assert not cache.requests


@pytest.mark.parametrize("mode,index,repeats", [("auto", 1, False), ("lidar", 2, True)])
def test_icp_combo_only_extends_explicit_lidar_start(render_slam, monkeypatch, mode, index, repeats):
    panel, cache = _panel()
    status = cache.services["slam_status"]
    status.update(modes=[mode, "rgbd"], icp_point_options=[6000, 3072, 1536], icp_points=6000)
    if repeats:
        status["support_options"] = [1, 3]
    seen = []

    def choose(label, current, items):
        seen.append((label, current, items))
        return True, index

    monkeypatch.setattr(imgui, "combo", choose)
    render_slam(panel)
    assert seen == [("LiDAR ICP limit##slam", 0, ["6,000", "3,072", "1,536"])]
    controller = panel._slam_panel
    assert not cache.requests and controller.perform("start")
    assert cache.requests[0][0] == ("service_call", "start_slam", mode, 3 if repeats else 1,
                                    status["icp_point_options"][index])


@pytest.mark.parametrize("mode", ["auto", "lidar"])
def test_icp_default_preserves_request_and_draft_resets_on_reboot(mode):
    panel, cache = _panel()
    status = cache.services["slam_status"]
    status.update(modes=[mode], support_options=[1, 3], icp_point_options=[6000, 3072, 1536])
    controller = SlamPanel(panel)
    controller.refresh()
    for repeats in (False, True):
        controller.require_repeats = repeats
        assert controller.perform("start")
        args, callbacks = cache.requests.pop()
        assert args == ("service_call", "start_slam", mode) + ((3,) if repeats else ())
        callbacks["on_result"](True)
    controller.icp_points = 1536
    cache.services["available_endpoints"][0]["instance_id"] = "second-boot"
    assert not controller.perform("start") and not cache.requests
    status["boot"] = "second-boot"
    controller.refresh()
    assert controller.icp_points == 6000 and controller.perform("start")
    assert cache.requests[0][0] == ("service_call", "start_slam", mode)


@pytest.mark.parametrize("options", [None, [6000], [6000, 1536, 3072], [6000, 3072, 1536, 512],
                                      (6000, 3072, 1536), [6000., 3072, 1536], [6000, True, 1536]])
def test_icp_capability_loss_between_draw_and_start_keeps_legacy_request(render_slam, monkeypatch, options):
    panel, cache = _panel()
    status = cache.services["slam_status"]
    status.update(modes=["lidar"], icp_point_options=[6000, 3072, 1536])
    controller = panel._slam_panel = SlamPanel(panel)
    controller.refresh()
    controller.icp_points = 3072
    status["icp_point_options"] = options
    assert controller.perform("start")
    args, callbacks = cache.requests.pop()
    assert args == ("service_call", "start_slam", "lidar")
    callbacks["on_result"](True)
    monkeypatch.setattr(imgui, "combo", lambda *args: pytest.fail("unsupported ICP combo"))
    render_slam(panel)
    assert controller.icp_points == 6000 and not cache.requests


@pytest.mark.parametrize("mode", ["rgbd", "stereo"])
def test_camera_modes_ignore_lidar_cap_even_with_saved_choice(render_slam, monkeypatch, mode):
    panel, cache = _panel()
    status = cache.services["slam_status"]
    status.update(modes=["lidar", mode], icp_point_options=[6000, 3072, 1536])
    controller = panel._slam_panel = SlamPanel(panel)
    controller.refresh()
    controller.icp_points, controller.mode = 3072, mode
    monkeypatch.setattr(imgui, "combo", lambda *args: pytest.fail("camera-only mode"))
    render_slam(panel)
    assert controller.perform("start")
    assert cache.requests[0][0] == ("service_call", "start_slam", mode)


def test_tracking_displays_reported_icp_limit_separately_from_scan_size(render_slam):
    panel, cache = _panel("tracking")
    status = cache.services["slam_status"]
    status.update(mode="lidar", requested_mode="auto", scan_points=3698, icp_points=1536)
    _, text = render_slam(panel)
    assert "LiDAR ICP limit 1,536 points per scan" in text and "Scan 3,698 points" in text
    for invalid in (None, 3072., 0, 6001):
        status["icp_points"] = invalid
        assert "ICP limit" not in render_slam(panel)[1]
    status.update(mode="rgbd", icp_points=1536)
    assert "ICP limit" not in render_slam(panel)[1] and not cache.requests


@pytest.mark.parametrize("options", [None, [1], [3], [1, 2], "1,3", [True, 3], [1., 3.]])
def test_unsupported_repeat_option_never_extends_legacy_request(render_slam, options):
    panel, cache = _panel()
    if options is not None:
        cache.services["slam_status"]["support_options"] = options
    boxes, _ = render_slam(panel)
    assert not boxes
    controller = panel._slam_panel
    # Simulate a preference left over when the source stops advertising
    # repeated scans between the last draw and the start action.
    controller.require_repeats = True
    assert controller.perform("start")
    assert cache.requests[-1][0] == ("service_call", "start_slam", "rgbd")


def test_sensor_and_graph_stats_distinguish_missing_photos_and_unverified_loops(render_slam):
    panel, cache = _panel("tracking")
    status = cache.services["slam_status"]
    status.update(mode="lidar", loops=4, tracking_hz=14, recorded_bytes=2**20, scan_points=3401,
                  pair_skew_ms=0., rgb_available=True)
    _, text = render_slam(panel)
    assert "Scan 3,401 points" in text and "Photo offset 0.00 ms" in text
    assert "Sensors 1.00 MiB" in text and "Tracked 14 fps" in text
    assert "Loop candidates 4" in text and "Graph accepted" not in text
    assert "Last valid input 0.09 s ago" in text and "Pilot processing 37 ms" in text
    cache.status.last_snapshot_age_s = .97
    status.update(rgb_available=False)
    _, text = render_slam(panel)
    assert "Last valid input 1.01 s ago" in text and "Tracked 14 fps" not in text
    assert "Photo offset" not in text
    status.update(phase="ready", accepted_loops=2)
    _, text = render_slam(panel)
    assert "Graph accepted 2 of 4 loop candidates" in text and "Tracked 14 fps" not in text
    status.update(accepted_loops=True, recorded_bytes=-1, scan_points=1.5)
    _, text = render_slam(panel)
    assert "Graph accepted" not in text and "MiB" not in text and "Scan 1.5" not in text


def test_tracking_reports_depth_and_support_without_a_live_checkbox(render_slam):
    panel, cache = _panel("tracking")
    status = cache.services["slam_status"]
    status.update(support_options=[1, 3], min_scans=3, usable_depth_fraction=.375)
    boxes, text = render_slam(panel)
    assert not boxes and "Usable depth 37.5%" in text
    assert "3 frames per cell" in text and "single hits" in text
    status.update(min_scans=1, usable_depth_fraction=0.)
    _, text = render_slam(panel)
    assert "Usable depth 0.0%" in text and "3 frames per cell" not in text
    status.update(phase="lost", usable_depth_fraction=None)
    _, text = render_slam(panel)
    assert "Usable depth" not in text and not cache.requests


@pytest.mark.parametrize("phase,action", [
    ("tracking", "pause"), ("paused", "resume"), ("lost", "finish"),
    ("optimizing", "cancel"), ("ready", "export")])
def test_explicit_actions_are_bound_to_live_pilot(phase, action):
    panel, cache = _panel(phase)
    c = SlamPanel(panel)
    c.refresh()
    c.placement = [1, 2, .32, 45]
    cache.status.pilot_online = False
    assert not c.perform(action)
    cache.status.pilot_online = True
    assert c.perform(action) and not c.perform(action)
    args, callbacks = cache.requests[-1]
    assert args[:2] == ("service_call", action + "_slam")
    assert args[2:] == ((1., 2., .32, 45.) if action == "export" else ())
    callbacks["on_error"]("busy")
    assert c.pending is None and c.error == "busy"
    assert not c.perform("start")


def test_scene_load_retains_explicit_reference_and_sim_session_checks():
    panel, cache = _panel("exported")
    sim = panel.servoing.session
    c = SlamPanel(panel)
    c.refresh()
    sim.active_sim_boot_id = "other"
    assert not c.perform("load")
    sim.active_sim_boot_id = "boot-preview"
    sim.supports_scene_rebuild = False
    assert not c.perform("load")
    sim.supports_scene_rebuild = True
    cache.services["slam_status"]["scene_revision"] = "bad"
    assert not c.perform("load")
    cache.services["slam_status"]["scene_revision"] = "c" * 64
    assert not cache.requests
    sim.send_command = lambda name, args: cache.requests.append((name, args)) or "load-id"
    assert c.perform("load")
    assert cache.requests == [("load_scene", dict(manifest="room/bundle/scene.json",
                                                 expected_revision="c" * 64))]
    assert not panel.servoing.scene_reference and not panel.servoing.scene_digest
    sim.snapshot.last_result = SimpleNamespace(request_id="other", ok=True, reason="wrong request")
    panel.servoing.refresh()
    assert panel.servoing.pending == "load_scene"
    sim.snapshot.last_result = SimpleNamespace(request_id="load-id", ok=True, reason="loaded")
    panel.servoing.refresh()
    assert not panel.servoing.pending and panel.servoing.notice == "loaded"


def _over_budget():
    panel, cache = _panel("exported")
    status = cache.services["slam_status"]
    status.update(collision_patches=72, collision_limit=64, omitted_patch_area_m2=0.,
                  export_placement=[2, -1.25, .32, 90],
                  patch_retry=dict(kept_patches=62, omitted_patches=10,
                                   omitted_area_m2=.018, min_area_m2=.003))
    return panel, cache, status


def test_export_uses_four_arguments_until_user_selects_reduced_copy(render_slam, monkeypatch):
    panel, cache, status = _over_budget()
    status["phase"] = "ready"
    c = SlamPanel(panel)
    c.refresh()
    c.placement = [0., 0., .25, 45.]
    assert not c.perform("retry") and c.perform("export")
    args, callbacks = cache.requests.pop()
    assert args == ("service_call", "export_slam", 0., 0., .25, 45.)
    callbacks["on_result"](True)

    status["phase"] = "exported"
    panel._slam_panel = c
    _, text = render_slam(panel)
    assert "72 collision patches" in text and "Sim allows 64" in text
    assert "keep 62" in text and "omit 10" in text and "0.018" in text and "0.003" in text
    assert "Small obstacles" in text and "original export will be retained" in text
    assert not c.perform("load") and not c.perform("export") and not cache.requests
    monkeypatch.setattr(imgui, "button", lambda name, *args: name.startswith("Export reduced copy"))
    render_slam(panel)
    assert len(cache.requests) == 1 and not c.perform("retry")
    assert cache.requests[0][0] == ("service_call", "export_slam", 2., -1.25, .32, 90., "c" * 64)


def test_over_budget_without_proposal_still_blocks_load_and_keeps_original(render_slam):
    panel, cache, status = _over_budget()
    status["patch_retry"] = None
    _, text = render_slam(panel)
    assert "72 collision patches" in text and "second copy" not in text
    c = panel._slam_panel
    assert not c.perform("load") and not c.perform("retry") and not cache.requests
    status.update(collision_patches=64, omitted_patch_area_m2=.018, scene_revision="b" * 64,
                  scene_reference="room/filtered/scene.json")
    sim = panel.servoing.session
    sim.active_sim_boot_id = "boot-preview"
    sim.supports_scene_rebuild = True
    _, text = render_slam(panel)
    assert "0.018" in text and "Small obstacles may be missing" in text
    assert not c.blocked(c.refresh(), "load") and not c.perform("retry") and not cache.requests


@pytest.mark.parametrize("bad", [
    {"collision_limit": True}, {"collision_limit": 128}, {"collision_limit": 0},
    {"collision_patches": 72.}, {"collision_patches": 60}, {"collision_patches": -1},
    {"omitted_patch_area_m2": float("nan")}, {"omitted_patch_area_m2": -1.},
    {"export_placement": None}, {"export_placement": [0, 0, 0]},
    {"export_placement": [True, 0, 0, 0]}, {"export_placement": [0, 0, 0, float("inf")]},
    {"patch_retry": "yes"}, {"patch_retry": {"kept_patches": 64}},
    {"scene_revision": "C" * 64}, {"scene_revision": ""}, {"scene_revision": "a" * 63},
    {"scene_reference": "../unsafe.json"}, {"source": ""}, {"boot": "previous"},
])
def test_invalid_collision_export_never_loads_or_retries(bad):
    panel, cache, status = _over_budget()
    status.update(bad)
    c = SlamPanel(panel)
    c.refresh()
    assert not c.perform("retry") and not c.perform("load") and not cache.requests


@pytest.mark.parametrize("bad", [
    {"kept_patches": 65, "omitted_patches": 7}, {"kept_patches": 0}, {"omitted_patches": 9},
    {"kept_patches": True}, {"omitted_patches": 10.}, {"omitted_area_m2": 0.},
    {"omitted_area_m2": float("inf")}, {"min_area_m2": float("nan")},
    {"min_area_m2": False}, {"min_area_m2": -1.}, {"unexpected": "field"},
])
def test_bad_patch_proposals_are_not_offered(bad):
    panel, cache, status = _over_budget()
    status["patch_retry"].update(bad)
    c = SlamPanel(panel)
    c.refresh()
    assert c.patch_retry is None and not c.perform("retry") and not cache.requests


@pytest.mark.parametrize("change", ["boot", "revision", "placement", "proposal", "offline"])
def test_reduced_copy_revalidates_the_exact_offer_on_click(change):
    panel, cache, status = _over_budget()
    c = SlamPanel(panel)
    assert not c.blocked(c.refresh(), "retry")
    if change == "boot":
        cache.services["available_endpoints"][0]["instance_id"] = "new-boot"
        status["boot"] = "new-boot"
    elif change == "revision":
        status["scene_revision"] = "b" * 64
    elif change == "placement":
        status["export_placement"][0] += 1.
    elif change == "proposal":
        status["patch_retry"]["min_area_m2"] = .004
    else:
        cache.status.pilot_online = False
    assert not c.perform("retry") and not cache.requests


def test_rejects_oversized_or_malformed_preview_data():
    assert not _geometry([[0, 0, 0, 0, 0, 0]]*5, 6, 4).size
    assert not _geometry([[0, 0, 0, 20, 20, 256]], 6, 4).size
    assert not _geometry([[0, 0, float("nan")]], 3, 4).size
    assert not _geometry([[0, 0, []]], 3, 4).size


def test_heading_and_vertical_references_are_independent():
    heading, up = _references(dict(heading_reference="initial_body", level="unverified"))
    assert "initial Go2 body" in heading and "unverified" in up
    assert _references(dict(heading_reference="initial_body", level="gravity")) == (
        heading, "Z aligned with gravity")
    unknown, fallback = _references({})
    assert "unavailable" in unknown and fallback == up


def test_map_only_connects_verified_segments_after_recovery(render_slam):
    panel, cache = _panel("tracking")
    status = cache.services["slam_status"]
    path = [[i, 0, 0] for i in range(6)]
    assert list(_path_edges(path, {})) == list(zip(path, path[1:]))
    # Two gaps may fall between the same retained pair after decimation.
    status.update(path=path, path_breaks=[2, 5], recoveries=3)
    assert list(_path_edges(path, status)) == [(path[i-1], path[i]) for i in (1, 3, 4)]
    _, text = render_slam(panel)
    assert "Verified recoveries 3" in text and "unobserved" in text
    assert not cache.requests


@pytest.mark.parametrize("breaks", [None, [], "1", [0], [-1], [4], [True], [1.], [2, 1],
                                     [2, 2], [[1]], [1, 2, 3, 4]])
def test_malformed_recovery_breaks_never_draw_a_bridge(breaks):
    path = [[i, 0, 0] for i in range(4)]
    assert not list(_path_edges(path, dict(recoveries=1, path_breaks=breaks)))
    assert not list(_path_edges(path, dict(recoveries=1)))


@pytest.mark.parametrize("count", [None, 0, -1, True, 1., "2", []])
def test_invalid_or_zero_recovery_count_makes_no_claim(render_slam, count):
    panel, cache = _panel("ready")
    cache.services["slam_status"]["recoveries"] = count
    assert "Verified recoveries" not in render_slam(panel)[1]
