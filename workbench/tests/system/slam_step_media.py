"""Optional headless desktop WebRTC load for the loopback Genesis step probe.

Each receiver records decoded publications on its own clock. The Sim sender
can repeat a picture on multiple RTP ticks, even during the quiet phase.
Camera publications are counted separately at the Sim frame hub.
"""
from contextlib import closing
import json
import os
import time


def _consume(settings, source, boot, output, sizes, ready, stop, capture=None):
    from elesim_ui.sim_session import UiSimSession
    from elesim_ui.webrtc import WebRtcVideoReceiver, available

    if not available():
        raise RuntimeError("desktop WebRTC requires aiortc and PyAV")
    decoded = {name: [] for name in sizes}
    pictures = {name: [] for name in sizes}
    captures = {name: [] for name in sizes}
    if capture is not None:
        import cv2
        cv2.setNumThreads(1)
        (output / 'views').mkdir()

    class Receiver(WebRtcVideoReceiver):
        # The desktop stamps each accepted picture under its publication lock.
        # Observe this assignment so polling the latest BGR view cannot hide a
        # frame or move its timestamp across a measurement phase boundary.
        @property
        def _last_frame_at(self):
            return self._published_at

        @_last_frame_at.setter
        def _last_frame_at(self, value):
            self._published_at = value
            if value > 0:
                decoded[self.stream_name].append(value)

    sim = UiSimSession(ui_id="ui_" + settings.system_id, sim_id=source,
                       settings=settings, receiver_factory=Receiver)
    session = None
    receivers = {}
    versions = {}
    progress = time.monotonic()
    try:
        with closing(sim):
            while not stop.wait(.01):
                snap = sim.snapshot
                if snap.session_id:
                    if (snap.active_sim_id, sim.active_sim_boot_id) != (source, boot):
                        raise RuntimeError("unexpected Sim video endpoint or boot")
                    if session is None:
                        session = snap.session_id
                if session and session != snap.session_id:
                    raise RuntimeError("Sim video session lost or replaced")
                for name in snap.connected_streams:
                    rx = sim.receiver(name)
                    if rx is None or receivers.setdefault(name, rx) is not rx:
                        raise RuntimeError(f"WebRTC receiver replaced: {name}")
                    version = rx.frame_version()
                    if version == versions.get(name):
                        continue
                    image = sim.frame(name)
                    if image is None:
                        continue
                    width, height = sizes[name]
                    if image.shape != (height, width, 3) or str(image.dtype) != "uint8":
                        raise RuntimeError(f"unexpected {name} BGR layout: {image.shape}")
                    versions[name] = version
                    # LatestFrameTrack sends a black fallback before a valid
                    # publication. Check the rendered room on both streams.
                    sample = image[::32, ::32]
                    if sample.max() > sample.min():
                        now = time.monotonic()
                        pictures[name].append(now)
                        # Sample the actual UI receiver. Video decoding and
                        # disk IO never run on the Genesis or Pilot thread.
                        rows = captures[name]
                        if (capture is not None and capture.is_set() and len(rows) < 750
                                and (not rows or now - rows[-1]["t"] >= .075)):
                            file = f"views/{name}-{len(rows):04d}.jpg"
                            if not cv2.imwrite(str(output/file), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                                raise OSError(f"could not save {name} frame")
                            rows.append(dict(t=now, file=file))
                if (session and snap.status is not None and set(snap.connected_streams) == set(sizes)
                        and all(pictures.values())):
                    ready.set()
                elif not ready.is_set() and time.monotonic() - progress > 10:
                    print("[step-media] waiting for Sim status and decoded frames",
                          snap.connected_streams, snap.last_error, flush=True)
                    progress = time.monotonic()
    finally:
        with (output / "media.json").open("x") as f:
            json.dump(dict(source=source, boot=boot, sizes=sizes, decoded=decoded,
                           nonuniform_views=pictures, captures=captures), f, allow_nan=False)
            f.write("\n")


class Media:
    """Start the Sim sender before the endpoint and the UI after its boot exists."""

    def __init__(self, stack, ctx, settings, source, output, cfg, *, record=False):
        from elesim_sim.main import _configure_video_encoder_environment, _webrtc_descriptor
        from elesim_sim.media import MediaWorkerClient, VideoStreamSpec

        if (os.environ.get("ROS_LOCALHOST_ONLY") != "1" or settings.network_interface != "lo"
                or settings.discovery_mode != "static" or settings.static_peers != ("127.0.0.1",)
                or source != "sim_" + settings.system_id or not settings.system_id.startswith("slam_step_")
                or cfg.use_hardware or not cfg.sim_camera_enable or not cfg.sim_observer_camera_enable):
            raise ValueError("WebRTC step probe requires a loopback Sim with both cameras")
        specs = {
            "observer": VideoStreamSpec("observer", cfg.sim_observer_camera_max_hz,
                                         cfg.sim_observer_camera_width, cfg.sim_observer_camera_height),
            "hand_eye_preview": VideoStreamSpec("hand_eye_preview", cfg.sim_camera_max_hz,
                                                 cfg.sim_camera_width, cfg.sim_camera_height),
        }
        _configure_video_encoder_environment(use_gpu=cfg.use_gpu)
        self.worker = MediaWorkerClient(specs, context=ctx)
        stack.callback(self.worker.close)
        self.worker.start()
        self.video_mailboxes = self.worker.mailboxes
        self.endpoint_options = dict(
            streams={name: _webrtc_descriptor(source, name) for name in specs},
            webrtc_offer_handler=self.worker.accept_offer,
            webrtc_session_close_handler=self.worker.close_session,
        )
        self.stack, self.ctx, self.settings = stack, ctx, settings
        self.source, self.output = source, output
        self.sizes = {name: (spec.width, spec.height) for name, spec in specs.items()}
        self.ready, self.stop = ctx.Event(), ctx.Event()
        self.capture = ctx.Event() if record else None

    def begin(self, boot):
        self.client = self.ctx.Process(target=_consume, name="step-ui-webrtc", args=(
            self.settings, self.source, boot, self.output, self.sizes, self.ready, self.stop, self.capture))
        self.client.start()
        self.stack.callback(self.close)

    def close(self):
        self.stop.set()
        self.client.join(8.)
        if self.client.is_alive():
            self.client.terminate()
            self.client.join(2.)
        if self.client.is_alive():
            self.client.kill()
            self.client.join(2.)
        if self.client.exitcode != 0:
            raise RuntimeError(f"WebRTC UI exited {self.client.exitcode}")

    def report(self, stamps):
        self.close()
        if not self.ready.is_set() or not self.worker.ready:
            raise RuntimeError("WebRTC sender or desktop session unavailable")
        log = json.loads((self.output / "media.json").read_text())
        result = {}
        for phase, (start, end) in stamps.items():
            result[phase] = {}
            for name, (width, height) in self.sizes.items():
                count = sum(start["t"] <= t < end["t"] for t in log["decoded"][name])
                visible = sum(start["t"] <= t < end["t"] for t in log["nonuniform_views"][name])
                published = end[name] - start[name]
                if count < 1 or visible < 1 or (phase != "quiet" and published < 1):
                    raise AssertionError(f"missing camera or decoded picture: {phase}/{name}")
                result[phase][name] = dict(width=width, height=height, decoded=count,
                    decoded_hz=count / (end["t"] - start["t"]), nonuniform_views=visible,
                    camera_publications=published)
        return result
