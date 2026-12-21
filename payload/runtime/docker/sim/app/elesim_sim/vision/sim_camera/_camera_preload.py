"""Import only in the fresh camera forkserver, before any worker starts."""

import gc
import os

import torch


_share_genesis = (
    os.environ.get("GALLIUM_DRIVER") == "d3d12"
    and os.environ.get("PYOPENGL_PLATFORM", "glx") == "glx"
)
if _share_genesis:
    # Import CPU definitions only. No scene, driver initialization or window
    # may be inherited by a render process.
    import genesis as gs
    import pyglet

    if gs.device is not None or pyglet.gl.current_context is not None or pyglet.app.windows:
        raise RuntimeError("camera preload cannot share an initialized renderer")


def prepare_child() -> None:
    if _share_genesis:
        # Xlib's event loop owns a notification pipe. Give each process a
        # separate queue and pipe before any display or GL context is created.
        pyglet.app.platform_event_loop = pyglet.app.PlatformEventLoop()


# A custom Torch build may start a native thread or initialize a device
# during import. Refuse to fork that state. Sim retries with spawn.
if torch.cuda.is_initialized() or len(os.listdir("/proc/self/task")) != 1:
    raise RuntimeError("camera preload requires a single thread and no CUDA context")

# Avoid dirtying the inherited object headers during worker collections.
# The collectors remain active for all subsequently created scene objects.
gc.freeze()
