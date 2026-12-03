import numpy as np
import pytest

from workbench.research.analysis import go2_loop_mesh_video as video


def test_map_axes_follow_command_heading_and_start_at_the_entry(tmp_path):
    state = np.zeros((25, 1, 13))
    state[..., 0] = np.linspace(10., 9.7, 25)[:, None]
    state[..., 1] = np.linspace(20., 18., 25)[:, None]
    state[..., 2] = .3
    state[..., 3] = 1.
    path = tmp_path / 'trace.npz'
    np.savez(path, state=state, heading=[np.pi/2], pos=state[:, :, None, :3],
             quat=state[:, :, None, 3:7], entries=[[1, -16]], idle_ticks=[84], links=['base'])
    replay = video.Replay.load(path)
    assert replay.idle_ticks.tolist() == [84]
    np.testing.assert_allclose(replay.backward_m[[0, -1], 0], [0., 2.])
    np.testing.assert_allclose(replay.lateral_m[[0, -1], 0], [0., .3])


def test_center_overlay_includes_reset_and_between_frame_dips(tmp_path, monkeypatch):
    state = np.zeros((25, 1, 13))
    state[..., 2] = .3
    state[..., 3] = 1
    sole = np.full((49, 1, 2), .18)
    sole[0, 0, 1] = .14
    sole[3, 0, 0] = .123
    floor = np.full_like(sole, .19)
    trace = dict(state=state, heading=[0.], pos=state[:, :, None, :3],
                 quat=state[:, :, None, 3:7], entries=[[0, 100]], links=['base'],
                 gap_m=np.full((48, 1, 2), .02), knee_sole_m=sole, knee_center_floor_m=floor)
    path = tmp_path / 'trace.npz'
    np.savez(path, **trace)
    replay = video.Replay.load(path)
    image = np.zeros((420, 600, 3), np.uint8)
    monkeypatch.setattr(video, 'render', lambda *args: image[:video.H].copy())
    rendered = []
    monkeypatch.setattr(video, 'label', lambda img, text, *args: rendered.append(text))
    for tick, minimum in [(0, '18.00 / 14.00'), (2, '12.30 / 14.00'), (24, '12.30 / 14.00')]:
        rendered.clear()
        video.draw_panel(image, None, None, replay, 0, tick, (0, 0), '', 2., 1, 20.)
        assert f'Knee to sole  {minimum} cm' in rendered
        assert 'Knee to floor  19.00 / 19.00 cm' in rendered
    trace['knee_sole_m'] = sole[1:]
    np.savez(path, **trace)
    with pytest.raises(ValueError, match='initial and 100 Hz'):
        video.Replay.load(path)
