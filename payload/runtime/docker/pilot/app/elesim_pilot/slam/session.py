"""Read-only mapping per camera boot. All camera I/O and reconstruction run off the control thread."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import json
from pathlib import Path
from threading import Event, RLock, Thread
import time
from uuid import uuid4

import numpy as np

from elesim_protocol import DdsTransportError
from elesim_protocol.environment_artifact import MAX_COLLISION_SHELLS

from .export_worker import ExportJob, run_export
from .gravity import GravityPairing
from .measured_arm import MeasuredArm
from .preview import Preview
from .recording import Observation, write_recording
from .replay import save_result, select
from .odometry import ICP_MAX_POINTS, validate_icp_points
from .tracker import Tracker

_CAPTURING = ('tracking', 'lost', 'paused')
_PROBE_SECONDS = 3.  # Allow two scans even at 1 Hz, plus discovery and optional photo wait.


@dataclass(frozen=True)
class Route:
    source: str
    boot: str
    role: str
    modes: tuple[str, ...]
    open_source: object

    @property
    def choices(self):
        if 'lidar' in self.modes and 'rgbd' in self.modes:
            return ('auto', *self.modes)
        return self.modes


@dataclass
class _Input:
    source: object
    metadata: dict
    tracker: Tracker
    stream: Iterator[tuple[float, Observation]]
    first: tuple[float, Observation] | None
    preview: Preview
    filter_stats: dict
    prefix: Observation | None = None
    selection_reason: str = ''


_ICP_OPTIONS = (ICP_MAX_POINTS, 3072, 1536)
_INSPECTION = 'lidar_inspection'
_INSPECTION_LIMIT = 128


class SlamSession:
    def __init__(self, root, wrist, *, icp_points=ICP_MAX_POINTS):
        self._icp_points = validate_icp_points(icp_points)
        self.root = Path(root).absolute()
        self.wrist = wrist
        self._lock = RLock()
        self._route = self._worker = self._pairing = None
        self._cancel, self._finish = Event(), Event()
        self._reset()

    def _reset(self, reason=''):
        self._view = dict(phase='idle', reason=reason, revision=0, frames=0, dropped=0,
                          heading_reference='initial_body', level='unverified')
        self._received = None
        self._updates = deque(maxlen=256)
        self._directory = None
        self._pairing = self._arm = None
        self._pause_epoch = 0
        self._resumed_at = None
        self._export_inputs = None

    def bind(self, route):
        with self._lock:
            self.cancel('source changed' if self._route else '')
            self._route = route

    def accept_telemetry(self, payload, **source):
        pairing, arm = self._pairing, self._arm
        if arm is not None:
            arm.accept(payload, **source)
        if pairing is not None:
            pairing.accept(payload, **source)

    def status(self):
        with self._lock:
            route = self._route
            available = route and self.wrist and not self._cancel.is_set()
            now = time.monotonic()
            age = None if self._received is None else now - self._received
            state = dict(self._view, support_options=[1, 3], source=route.source if route else '',
                         boot=route.boot if route else '', age_s=age,
                         modes=list(route.choices) if available else [])
            if "lidar" in state["modes"]:
                state["icp_point_options"] = list(_ICP_OPTIONS)
            if state["phase"] in ("tracking", "lost"):
                state["tracking_hz"] = sum(t > now - 1. for t in self._updates)
            if state.get("patch_retry"):
                state["patch_retry"] = state["patch_retry"].copy()
            if "export_placement" in state:
                state["export_placement"] = state["export_placement"].copy()
            return state

    def _require(self, *phases):
        if self._view['phase'] not in phases:
            raise RuntimeError('mapping is ' + self._view['phase'])

    def start(self, mode, min_scans=1, icp_points=None):
        with self._lock:
            self._require('idle', 'failed', 'exported')
            if type(min_scans) is not int or min_scans not in (1, 3):
                raise ValueError("expected 1 or 3 supporting captures")
            if icp_points is None:
                icp_points = self._icp_points
            elif (mode not in ('auto', 'lidar', _INSPECTION) or type(icp_points) is not int
                  or icp_points not in _ICP_OPTIONS):
                raise ValueError("expected an advertised LiDAR point limit")
            route = self._route
            if (not route or not self.wrist or mode not in route.choices
                    or (mode == _INSPECTION and not {'lidar', 'rgbd'}.issubset(route.modes))):
                raise RuntimeError("no compatible mapping source")
            if self._worker:
                raise RuntimeError("previous mapping worker is stopping")
            self._reset()
            if route.role == 'robot':
                self._pairing = GravityPairing(route.source, route.boot)
                self._arm = MeasuredArm(route.source, route.boot)
            self._directory = self.root / ('slam-' + uuid4().hex)
            self._view.update(phase='tracking', requested_mode=mode, mode=mode, min_scans=min_scans,
                              reason='waiting for a verified observation')
            if mode == _INSPECTION:
                self._view.update(mode='lidar', inspection_frames=0)
            if mode in ('lidar', _INSPECTION):
                self._view['icp_points'] = icp_points
            self._launch(self._capture, route, mode, self._directory, self._pairing,
                         min_scans, icp_points)
        return True

    def _launch(self, task, *args):
        self._cancel.clear()
        self._finish.clear()

        def run():
            try:
                result = task(*args)
            except Exception as exc:
                result = dict(phase='failed', reason=str(exc)[:256] or type(exc).__name__)
            with self._lock:
                if not self._cancel.is_set():
                    self._view.update(result)
                self._worker = None
                self._cancel.clear()
                self._pairing = self._arm = None
        self._worker = Thread(target=run, name='pilot-slam', daemon=True)
        self._worker.start()

    def pause(self):
        with self._lock:
            self._require('tracking', 'lost')
            self._pause_epoch += 1
            self._view.update(phase='paused', reason='')
        return True

    def resume(self):
        with self._lock:
            self._require('paused')
            self._resumed_at = time.monotonic()
            self._pause_epoch += 1
            self._view.update(phase='lost', reason='waiting for geometric registration')
        return True

    def finish(self):
        with self._lock:
            self._require(*_CAPTURING)
            self._view.update(phase='optimizing', reason='')
            self._finish.set()
        return True

    def cancel(self, reason=''):
        with self._lock:
            if self._worker:
                self._cancel.set()
            self._reset(str(reason)[:256])
        return True

    def close(self):
        self.bind(None)
        worker = self._worker
        if worker:
            worker.join(timeout=1.)

    def _pending(self, source, pairing, stats=None):
        # Pair either arrival order without putting pressure on the DDS reader.
        # Wait at most 150 ms or four frames on Robot. Sim has no IMU stream.
        pending, up = deque(), {}
        geometry = getattr(self.wrist, "robot_filter", None)
        mask = geometry() if geometry else None
        arm = self._arm
        if stats is None:
            stats = {}
        if mask is not None:
            stats.update(model=mask.model, processed_points=0, unmeasured_points=0, invalid_photos=0,
                         max_pair_wait_ms=0., max_filter_ms=0.)
        last = time.monotonic()
        deadline = last + _PROBE_SECONDS
        epoch = self._pause_epoch
        while not self._cancel.is_set():
            finishing = self._finish.is_set()
            frame = (getattr(source, "drain", lambda: None)() if finishing
                     else source.read(timeout_s=.05))
            now = time.monotonic()
            with self._lock:
                if self._cancel.is_set():
                    return
                if self._view['phase'] == 'paused' or epoch != self._pause_epoch:
                    # A single, unbuffered input returned after Resume can be
                    # admitted immediately. Paired inputs may contain an older
                    # eye or scan. Never reuse a read spanning a whole pause.
                    resumed = (self._view['phase'] == 'lost' and self._pause_epoch == epoch + 1
                               and self._resumed_at is not None and now >= self._resumed_at)
                    epoch = self._pause_epoch
                    pending.clear()
                    up.clear()
                    if arm is not None:
                        arm.clear()
                    if hasattr(source, 'discard_pending'):
                        source.discard_pending()
                    last = now
                    deadline = now + _PROBE_SECONDS
                    if not (resumed and frame is not None and frame.right_bgr is None
                            and frame.capture_clock is None and frame.image_stamp is None):
                        continue
                if not finishing and self._finish.is_set():
                    # Only drain previously queued observations after Finish.
                    continue
                if self._view.get('mode') == 'auto':
                    if now >= deadline or finishing:
                        return
                elif not finishing and frame is None and now - last > 1.:
                    reason = source.diagnostics.get("last_error") or "no fresh observation"
                    self._view.update(phase='lost', reason=reason)
            if frame is not None:
                if mask is not None and frame.lidar is not None and frame.bgr is not None:
                    try:
                        self.wrist(frame.q)
                    except ValueError:
                        # Camera telemetry outside the calibrated arm limits
                        # invalidates that photo only. Keep the body scan.
                        stats["invalid_photos"] += 1
                        frame = replace(frame, q=None, bgr=None, K=None, depth_m=None,
                                        image_seq=None, image_stamp=None)
                pending.append((now, frame))
                last = now
                if pairing and frame.bgr is not None and frame.q is not None:
                    up.update(pairing.associate(frame, source.camera_calibration, self.wrist(frame.q)))
            if pairing and pending:
                up.update(pairing.poll())
            while pending:
                received, obs = pending[0]
                if not finishing and pairing and len(pending) < 4 and now-received < .15:
                    if obs.bgr is not None and obs.seq not in up:
                        break
                    if arm is not None and arm.awaiting(obs):
                        break
                pending.popleft()
                if obs.seq in up:
                    obs = replace(obs, up_body=up.pop(obs.seq))
                if mask is not None:
                    started = time.monotonic()
                    meta = source.metadata
                    joints = (source.joint_samples(obs.stamp)
                              if obs.lidar is not None and hasattr(source, "joint_samples") else ())
                    if obs.lidar is not None and arm is not None:
                        joints = arm.samples(obs.stamp, joints)
                    obs = mask.apply(obs, T_BL=meta["T_BL"], baseline_m=meta["baseline_m"],
                                     samples=joints)
                    stats["max_filter_ms"] = max(stats["max_filter_ms"], (time.monotonic()-started)*1e3)
                    if obs.lidar is not None:
                        stats["unmeasured_points"] = mask.unknown_returns
                        stats["processed_points"] += len(obs.lidar)
                        if obs.capture_clock is not None:
                            wait = received - obs.capture_clock.received_s
                            stats["max_pair_wait_ms"] = max(stats["max_pair_wait_ms"], wait*1e3)
                yield received, obs
            if up:
                retained = {obs.seq for _, obs in pending}
                up = {seq: u for seq, u in up.items() if seq in retained}
            if finishing and frame is None:
                return

    def _prepare(self, route, source, mode, pairing, automatic, icp_points):
        stats = {}
        stream = self._pending(source, pairing, stats)
        failure = None
        candidate = None
        epoch = self._pause_epoch
        for pair in stream:
            if epoch != self._pause_epoch:
                epoch, candidate = self._pause_epoch, None
            if candidate is None:
                metadata = source.metadata
                if (metadata['source'], metadata['boot']) != (route.source, route.boot):
                    raise ValueError('unexpected mapping source or boot')
                tracker = Tracker(self.wrist, metadata, mode, icp_points=icp_points)
                candidate = _Input(source, metadata, tracker, stream, pair, Preview(), stats)
                if not automatic:
                    return candidate, ''
            # The first node merely defines the origin. Require a real motion
            # constraint before either publishing a pose or creating a recording.
            frame = select(pair[1], mode)
            if candidate.tracker.push(frame) is None:
                failure = candidate.tracker.failures[-1][1]
                candidate = None
                continue
            if candidate.prefix is None:
                candidate.prefix = frame
                candidate.preview.update(candidate.tracker)
                continue
            with self._lock:
                if self._cancel.is_set() or self._finish.is_set():
                    break
                if epoch != self._pause_epoch or self._view['phase'] == 'paused':
                    candidate = None
                    continue
                self._view.update(mode=mode, reason='')
                if mode == 'lidar':
                    self._view['icp_points'] = icp_points
            candidate.first = pair
            return candidate, ''
        if source.diagnostics.get('rejected') and failure is None:
            failure = 'sensor data rejected before registration'
        return None, failure or 'no fresh pair of observations'

    @contextmanager
    def _input(self, route, requested, pairing, icp_points):
        automatic = requested == 'auto'
        reason = ''
        for mode in (('lidar', 'rgbd') if automatic else (requested,)):
            with self._lock:
                if self._cancel.is_set() or (automatic and self._finish.is_set()):
                    raise ValueError('stopped before input selection')
                if automatic:
                    if reason and pairing:
                        # Never associate a delayed camera measurement to a scan
                        # ID from the abandoned LiDAR timeline.
                        self._pairing = pairing = GravityPairing(route.source, route.boot)
                    name = 'LiDAR' if mode == 'lidar' else 'ZED RGB-D'
                    self._view.update(selection_reason=reason, reason=f'Checking {name} registration')
            with ExitStack() as stack:
                try:
                    source = route.open_source(mode)
                    stack.callback(source.close)
                    source.start()
                except (DdsTransportError, OSError):
                    if not automatic or mode != 'lidar':
                        raise
                    reason = 'LiDAR subscriber unavailable'
                    continue
                tracking_mode = 'lidar' if mode == _INSPECTION else mode
                candidate, failure = self._prepare(route, source, tracking_mode, pairing, automatic, icp_points)
                if candidate is None:
                    if not automatic:
                        raise ValueError('no verified observations')
                    if mode == 'rgbd':
                        raise ValueError(f'ZED RGB-D failed to start ({failure})')
                    reason = f'LiDAR skipped ({failure})'
                    continue
                if automatic:
                    candidate.selection_reason = reason or 'Two LiDAR scans registered'
                    with self._lock:
                        if self._cancel.is_set():
                            raise ValueError('cancelled during input selection')
                        self._view.update(selection_reason=candidate.selection_reason)
                yield candidate
                return

    def _capture(self, route, requested, directory, pairing, min_scans, icp_points):
        with self._input(route, requested, pairing, icp_points) as capture:
            source, tracker, preview = capture.source, capture.tracker, capture.preview
            mode = tracker.mode

            recorded_bytes = 0

            def progress(size):
                nonlocal recorded_bytes
                recorded_bytes = size

            def observations(tracking):
                pair, capture.first = capture.first, None
                seen = photos = inspection_frames = 0
                registered = capture.prefix is not None
                if registered:
                    # The live tracker already owns both verified nodes.
                    seen = 1
                    photos = int(capture.prefix.bgr is not None)
                    yield capture.prefix
                    capture.prefix = None
                while pair is not None and not self._cancel.is_set():
                    received, frame = pair
                    if registered:
                        # The tracker holds only valid LiDAR rows. Archive the
                        # full second probe frame, exactly as for the first.
                        frame, pose = select(frame, mode), tracker.poses[-1]
                        registered = False
                        yield frame
                    else:
                        raw = frame
                        frame = select(raw, mode)
                        # Both operations only read the current observation.
                        # Serialize it while registration runs, then join
                        # before touching the graph or reading another frame.
                        result = tracking.submit(tracker.push, frame)
                        # Never pass wrist range to the body estimator. Limit
                        # the optional recording to a short close-up survey.
                        if (requested == _INSPECTION and inspection_frames < _INSPECTION_LIMIT
                                and raw.depth_m is not None and frame.bgr is not None
                                and frame.image_stamp is not None and frame.q is not None):
                            inspection_frames += 1
                            if inspection_frames == _INSPECTION_LIMIT and hasattr(source, 'stop_inspection'):
                                source.stop_inspection()
                            yield replace(frame, depth_m=raw.depth_m)
                        else:
                            yield frame
                        pose = result.result()
                    seen += 1
                    photos += frame.bgr is not None
                    status = dict(frames=len(tracker.poses), loops=len(tracker.loops),
                                  recoveries=len(tracker.recoveries),
                                  rgb_frames=photos, missing_rgb=seen-photos, recorded_bytes=recorded_bytes,
                                  dropped=sum(source.diagnostics.get(k, 0) for k in ('gaps', 'rejected'))
                                          + len(tracker.failures),
                                  level='gravity' if tracker.gravity else 'unverified')
                    if requested == _INSPECTION:
                        status['inspection_frames'] = inspection_frames
                    if mode == 'lidar':
                        status['scan_points'] = 0 if frame.lidar is None else len(frame.lidar)
                        status['pair_skew_ms'] = (
                            abs(frame.image_stamp - frame.lidar_stamp) * 1000.
                            if frame.bgr is not None and frame.image_stamp is not None
                            and frame.lidar_stamp is not None else None)
                        status['rgb_available'] = frame.bgr is not None
                        status['image_error'] = source.diagnostics.get('image_error', '')
                    if pose is not None:
                        status.update(preview.update(tracker), revision=len(tracker.poses))
                        depth = tracker.last.depth
                        if depth is not None:
                            status['usable_depth_fraction'] = float(
                                np.count_nonzero((depth >= .12) & (depth <= 10.)) / depth.size)
                    else:
                        status['usable_depth_fraction'] = None
                    status['latency_ms'] = (time.monotonic() - received) * 1e3
                    with self._lock:
                        if self._cancel.is_set():
                            return
                        if self._view['phase'] in ('tracking', 'lost'):
                            status.update(phase=tracker.state,
                                          reason='' if pose is not None else tracker.failures[-1][1])
                        if pose is not None:
                            self._received = received
                            # Auto admission publishes both verified poses together.
                            added = status['frames'] - self._view['frames']
                            self._updates.extend([time.monotonic()] * added)
                        self._view.update(status)
                    if seen == tracker.max_nodes:
                        break
                    pair = next(capture.stream, None)
            directory.mkdir(parents=True, exist_ok=False)
            with (tracker.live_tracking(),
                  ThreadPoolExecutor(max_workers=1, thread_name_prefix="slam-track") as tracking):
                meta = write_recording(directory/'sensors', observations(tracking),
                                       progress=progress, **capture.metadata)
            # A LiDAR session may acquire its first calibrated image late.
            (directory/'camera.json').write_text(json.dumps(dict(
                calibration=source.camera_calibration, mode=mode, requested_mode=requested,
                selection_reason=capture.selection_reason, min_scans=min_scans, source=route.source,
                boot=route.boot, diagnostics=source.diagnostics, self_filter=capture.filter_stats), allow_nan=False) + '\n')
        with self._lock:
            if self._cancel.is_set():
                return {}
            self._view.update(phase='optimizing', reason='', recorded_bytes=recorded_bytes)
        if len(tracker.poses) < 2:
            raise ValueError("no verified inter-frame motion constraint")
        save_result(tracker, directory/'sensors', directory/'map', meta, min_scans=min_scans)
        view = preview.final(directory/'map', tracker.last.frame)
        return dict(view, phase='ready', reason='', revision=len(tracker.poses)+1,
                    loops=len(tracker.loops), accepted_loops=len(tracker.accepted_loops))

    def export(self, x, y, z, yaw_deg, retry_revision=None):
        if any(type(v) not in (float, int) or not -1e6 < v < 1e6 for v in (x, y, z, yaw_deg)):
            raise ValueError("expected finite map placement")
        placement = [x, y, z, yaw_deg]
        with self._lock:
            retry = None
            if retry_revision is None:
                self._require('ready')
            else:
                self._require('exported')
                retry = self._view.get("patch_retry")
                if (not retry or type(retry_revision) is not str or retry_revision != self._view['scene_revision']
                        or placement != self._view["export_placement"] or not self._export_inputs):
                    raise ValueError("no matching collision patch proposal")
            self._view.update(phase='exporting', reason='')
            self._launch(self._export, self._directory, self._view['level'], placement, retry,
                         retry_revision, self._export_inputs, self._view.get('requested_mode') == _INSPECTION)
        return True

    def _export(self, directory, level, placement, retry, revision, inputs, inspection):
        job = ExportJob(directory, level, placement, retry, revision, inputs, inspection)
        report = run_export(job, self._cancel)
        patches = report["patches"]
        with self._lock:
            if not self._cancel.is_set():
                self._export_inputs = report['input_sha256']
        supplement = {}
        if inspection:
            supplement = dict(inspection_faces=report['inspection'].get('faces', 0),
                              inspection_reason=report['inspection'].get('reason', ''))
        return dict(phase='exported', reason='', scene_revision=report['revision'], **supplement,
                    scene_reference=(job.destination / report['scene']).relative_to(self.root).as_posix(),
                    collision_patches=patches['kept_patches'], collision_limit=MAX_COLLISION_SHELLS,
                    omitted_patch_area_m2=patches['omitted_area_m2'], patch_retry=patches.get('retry'),
                    export_placement=placement,
                    observed_area_fraction=report['observed_area_fraction'])
