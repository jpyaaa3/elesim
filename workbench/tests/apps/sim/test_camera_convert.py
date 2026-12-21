from __future__ import annotations

import numpy as np
import pytest

import elesim_sim.vision.sim_camera.convert as convert_module
from elesim_sim.vision.sim_camera.convert import (
    depth_to_uint16,
    resize_cpu_if_needed,
    rgb_to_bgr,
)


def test_raster_kernels_match_numpy_for_flipped_rgba_and_depth_boundaries(monkeypatch):
    numba = pytest.importorskip("numba")
    if numba.config.DISABLE_JIT:
        pytest.skip("Numba JIT is disabled")
    monkeypatch.setattr(convert_module, "_raster_rgb", None)
    monkeypatch.setattr(convert_module, "_raster_depth", None)
    rgb = np.arange(4 * 3 * 4, dtype=np.uint8).reshape(4, 3, 4)
    metres = np.arange(65536, dtype=np.float32).reshape(256, 256) / np.float32(1000)
    metres[0, :6] = np.nan, np.inf, -np.inf, -1, 66, 1.234
    original = metres.copy()
    expected = depth_to_uint16(metres, target_width=256, target_height=256)
    convert_module.prepare_raster_converters(depth=True)
    assert convert_module._raster_depth is not None and convert_module._raster_rgb is not None
    for direction in (1, -1):
        actual = depth_to_uint16(metres[::direction, :, None], target_width=256, target_height=256)
        np.testing.assert_array_equal(actual, expected[::direction])
        color = rgb_to_bgr(rgb[::direction], target_width=3, target_height=4)
        np.testing.assert_array_equal(color, rgb[::direction, :, 2::-1])
        assert color.flags.c_contiguous and actual.flags.c_contiguous
    np.testing.assert_array_equal(original, metres)


@pytest.fixture
def cuda_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        pytest.skip("torch is not installed")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required for GPU conversion")
    return torch


def test_cpu_conversion_preserves_rgb_channel_order_and_depth_units() -> None:
    rgb = np.array(
        [
            [[0.0, 0.5, 1.0], [1.0, 0.25, 0.0]],
        ],
        dtype=np.float32,
    )
    depth = np.array([[0.0, 1.25]], dtype=np.float32)
    timings: list[tuple[str, float]] = []

    color = rgb_to_bgr(
        rgb,
        target_width=2,
        target_height=1,
        timing_sink=lambda name, value: timings.append((name, value)),
    )
    depth_mm = depth_to_uint16(
        depth,
        target_width=2,
        target_height=1,
        timing_sink=lambda name, value: timings.append((name, value)),
    )

    assert color.dtype == np.uint8
    assert color.shape == (1, 2, 3)
    np.testing.assert_array_equal(
        color,
        np.array([[[255, 127, 0], [0, 63, 255]]], dtype=np.uint8),
    )
    np.testing.assert_array_equal(depth_mm, np.array([[0, 1250]], dtype=np.uint16))
    assert {name for name, _value in timings} == {"rgb_convert", "depth_convert"}


def test_cpu_resize_keeps_color_and_depth_interpolation_contract() -> None:
    color = np.zeros((1, 2, 3), dtype=np.uint8)
    color[0, 1] = [255, 0, 0]
    depth = np.array([[1000, 2000]], dtype=np.uint16)
    names: list[str] = []

    resized_color, resized_depth = resize_cpu_if_needed(
        color,
        depth,
        target_width=4,
        target_height=2,
        timing_sink=lambda name, _value: names.append(name),
    )

    assert resized_color.shape == (2, 4, 3)
    assert resized_depth.shape == (2, 4)
    assert resized_color.dtype == np.uint8
    assert resized_depth.dtype == np.uint16
    np.testing.assert_array_equal(resized_color[:, :, 0], [[0, 64, 191, 255]] * 2)
    np.testing.assert_array_equal(resized_color[:, :, 1:], 0)
    np.testing.assert_array_equal(resized_depth, [[1000, 1000, 2000, 2000]] * 2)
    assert names == ["rgb_resize", "depth_resize"]


@pytest.mark.parametrize(
    ("converter", "helper"),
    (
        (rgb_to_bgr, "_cuda_rgb_to_bgr"),
        (depth_to_uint16, "_cuda_depth_to_uint16"),
    ),
)
def test_cuda_conversion_errors_are_not_hidden_by_a_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch, converter, helper: str
) -> None:
    monkeypatch.setattr(convert_module, "_is_cuda_tensor", lambda _value: True)

    def fail(*_args, **_kwargs):
        raise RuntimeError("device conversion failed")

    monkeypatch.setattr(convert_module, helper, fail)

    with pytest.raises(RuntimeError, match="device conversion failed"):
        converter(object(), target_width=2, target_height=2, prefer_gpu=True)


@pytest.mark.parametrize(
    "value",
    (
        np.zeros((2, 2, 2), dtype=np.float32),
        np.zeros((2, 2, 3), dtype=np.float32),
    ),
)
def test_depth_conversion_rejects_non_singleton_channel(value: np.ndarray) -> None:
    with pytest.raises(ValueError, match="HxW or HxWx1"):
        depth_to_uint16(value, target_width=2, target_height=2, prefer_gpu=False)


def test_cuda_conversion_matches_cpu_within_one_uint8_level(cuda_torch) -> None:
    torch = cuda_torch

    rgb = torch.tensor(
        [
            [[0.0, 0.5, 1.0], [1.0, 0.25, 0.0]],
            [[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]],
        ],
        dtype=torch.float32,
        device="cuda",
    )
    depth = torch.tensor(
        [[0.0, 1.25], [2.0, float("nan")]],
        dtype=torch.float32,
        device="cuda",
    )
    cpu_color = rgb_to_bgr(
        rgb.cpu().numpy(), target_width=4, target_height=3, prefer_gpu=False
    )
    gpu_color = rgb_to_bgr(
        rgb, target_width=4, target_height=3, prefer_gpu=True
    )
    cpu_depth = depth_to_uint16(
        depth.cpu().numpy(), target_width=4, target_height=3, prefer_gpu=False
    )
    cpu_color, cpu_depth = resize_cpu_if_needed(
        cpu_color,
        cpu_depth,
        target_width=4,
        target_height=3,
    )
    gpu_depth = depth_to_uint16(
        depth, target_width=4, target_height=3, prefer_gpu=True
    )

    assert gpu_color.shape == cpu_color.shape == (3, 4, 3)
    assert gpu_depth.shape == cpu_depth.shape == (3, 4)
    assert int(np.max(np.abs(gpu_color.astype(np.int16) - cpu_color.astype(np.int16)))) <= 1
    np.testing.assert_array_equal(gpu_depth, cpu_depth)


def test_genesis_cuda_rgb_conversion_avoids_scalar_readback(cuda_torch) -> None:
    torch = cuda_torch

    rgb = torch.rand((8, 8, 3), dtype=torch.float32, device="cuda")
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        result = rgb_to_bgr(
            rgb,
            target_width=8,
            target_height=8,
            prefer_gpu=True,
            normalized_float=True,
        )

    assert result.shape == (8, 8, 3)
    assert not any(
        "local_scalar_dense" in event.key
        for event in profile.key_averages()
    )
