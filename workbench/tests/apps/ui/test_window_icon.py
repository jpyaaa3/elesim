from elesim_ui import window_icon


def test_window_icon_sizes_and_alpha(monkeypatch):
    target = object()
    calls = []
    monkeypatch.setattr(window_icon.glfw, "get_platform", lambda: 0, raising=False)
    monkeypatch.setattr(window_icon.glfw, "set_window_icon", lambda *args: calls.append(args))
    window_icon.set_window_icon(target)
    (window, count, images), = calls
    assert window is target
    assert count == len(images) == 5
    assert {width for width, _, _ in images} == {16, 32, 48, 64, 128}
    for width, height, pixels in images:
        assert width == height == len(pixels) == len(pixels[0])
        assert pixels[0][0][3] == 0
        assert pixels[height // 2][width // 2][3] == 255
