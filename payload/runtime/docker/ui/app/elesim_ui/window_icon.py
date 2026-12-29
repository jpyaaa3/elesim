"""EleSim window icons for desktop shells and WSLg."""

from pathlib import Path

import glfw
import numpy as np


def set_window_icon(window) -> None:
    # Native Wayland uses a desktop entry and does not support glfwSetWindowIcon.
    if hasattr(glfw, "get_platform") and glfw.get_platform() == glfw.PLATFORM_WAYLAND:
        return
    # RGBA rasters of setup_web/icon.svg, bundled for standalone UI and mock runs.
    with np.load(Path(__file__).with_name("icon.npz"), allow_pickle=False) as icons:
        images = [(pixels.shape[1], pixels.shape[0], pixels.tolist())
                  for pixels in icons.values()]
    glfw.set_window_icon(window, len(images), images)
