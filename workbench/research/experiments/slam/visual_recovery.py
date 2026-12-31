"""Practice-only visual recovery after a range outage.

Run with one BLAS thread: python3 -m workbench.research.experiments.slam.visual_recovery
The output compares the production tracker to an offline subclass. Neither
the original estimator nor the new fit receives labels or other range modes.
Only the proposal and veto landmark identities are disjoint. As in ordinary
odometry, the direct two-view registration re-detects corners and can sample
the same pixels. Its measurements and the continuity test are correlated.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from elesim_pilot.slam.continuity import ImageTracks, _spread
from elesim_pilot.slam.geometry import Wrist, body_motion, inverse, transform
from elesim_pilot.slam.odometry import _gray_pair
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.replay import select
from elesim_pilot.slam.tracker import Tracker, _within
from workbench.research.analysis.slam_score import _pose_errors, _trajectory
from .qualification_capture import PLATE, capture


def _pnp(xyz, uv, k, shape):
    """Same AP3P, LM, spread, cheirality and residual gates as rgbd_motion."""
    uv = uv.astype(float)
    for radius in (.5, 1.):
        ok, r, t, ids = cv2.solvePnPRansac(
            xyz, uv, k, None, iterationsCount=150, reprojectionError=radius,
            confidence=.999, flags=cv2.SOLVEPNP_AP3P)
        if ok and ids is not None and len(ids) >= max(12, .4*len(uv)):
            break
    else:
        raise ValueError("insufficient PnP consensus")
    xyz, uv = xyz[ids.ravel()], uv[ids.ravel()]
    spread = np.linalg.svd((uv - uv.mean(0))/shape[::-1], compute_uv=False)
    if spread[-1] < .05*np.sqrt(len(uv)):
        raise ValueError("insufficient PnP spatial support")
    r, t = cv2.solvePnPRefineLM(xyz, uv, k, None, r, t)
    camera = np.eye(4)
    camera[:3, :3], camera[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    fitted = transform(camera, xyz)
    if not np.isfinite(fitted).all() or (fitted[:, 2] <= 0).any():
        raise ValueError("invalid PnP projection")
    projected = fitted[:, :2] / fitted[:, 2:] * k.diagonal()[:2] + k[:2, 2]
    if np.median(np.linalg.norm(projected-uv, axis=1)) > 1.25:
        raise ValueError("excessive PnP residual")
    return inverse(camera)


def _flow(old, new, pixels, seed, size):
    # The calibrated warp has already removed the bulk motion. Coarser
    # pyramids mix black image borders and parallax from different surfaces.
    opts = dict(winSize=(size, size), maxLevel=0, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    xy, valid, error = cv2.calcOpticalFlowPyrLK(old, new, pixels, seed.astype(np.float32), **opts)
    back, checked, _ = cv2.calcOpticalFlowPyrLK(new, old, xy, pixels.copy(), **opts)
    keep = ((valid.ravel() != 0) & (checked.ravel() != 0)
            & (xy >= 0).all(1) & (xy < new.shape[::-1]).all(1))
    return xy, keep, error.ravel(), np.linalg.norm(back-pixels, axis=1)


def _disparity(left, right, uv, depth, scale):
    # Only refine corners that SGBM already accepted in both directions.
    guess = scale/depth
    seed = uv.copy()
    seed[:, 0] -= guess
    xy, keep, error, back = _flow(left, right, uv, seed, 11)
    disparity = uv[:, 0] - xy[:, 0]
    keep &= ((error < 26) & (back < .5) & (disparity >= 1.)
             & (abs(disparity-guess) < .75) & (abs(xy[:, 1]-uv[:, 1]) < .5))
    return keep, scale/disparity[keep]


def _register(a, b, prior, baseline):
    """Derotate for patch search only. PnP uses native optical coordinates."""
    if not np.array_equal(a.frame.K, b.frame.K):
        raise ValueError("changed intrinsics")
    old, new, k = _gray_pair(a.frame.bgr, b.frame.bgr, a.frame.K)
    valid = np.isfinite(a.depth) & (a.depth > 0)
    corners = cv2.goodFeaturesToTrack(old, 900, .01, 6, mask=valid.astype(np.uint8), blockSize=5)
    if corners is None:
        raise ValueError("no textured features with depth")
    pixels = corners.reshape(-1, 2)
    count = len(pixels)
    x, y = pixels.astype(int).T
    depth = a.depth[y, x]
    if baseline is not None:
        right = cv2.cvtColor(a.frame.right_bgr, cv2.COLOR_BGR2GRAY)
        keep, depth = _disparity(old, right, pixels, depth, k[0, 0]*baseline)
        pixels = pixels[keep]
    rays = np.column_stack(((pixels-k[:2, 2])/k.diagonal()[:2], np.ones(len(pixels))))
    xyz = rays * depth[:, None]
    guess = inverse(a.mount) @ prior @ b.mount
    rotated = xyz - guess[:3, 3]
    front = (rotated[:, 2] > 0) & ((rotated @ guess[:3, :3])[:, 2] > 0)
    if front.sum() < 12:
        raise ValueError("too few visible features")
    pixels, xyz, rotated = pixels[front], xyz[front], rotated[front]
    H = k @ guess[:3, :3] @ np.linalg.inv(k)
    warped = cv2.warpPerspective(new, H, new.shape[::-1])
    seed = rotated[:, :2]/rotated[:, 2:] * k.diagonal()[:2] + k[:2, 2]
    xy, keep, error, back = _flow(old, warped, pixels, seed, 21)
    native = np.column_stack((xy, np.ones(len(xy)))) @ np.linalg.inv(H).T
    uv = native[:, :2] / np.maximum(native[:, 2:], 1e-9)
    keep &= ((back < 1.2) & (error < 32) & (native[:, 2] > 0)
             & (uv >= 0).all(1) & (uv < new.shape[::-1]).all(1))
    # Even corners rejected by disparity refinement count against overlap.
    if keep.sum() < max(12, .15*count):
        raise ValueError("insufficient bidirectional image overlap")
    delta = _pnp(xyz[keep], uv[keep], k, new.shape)
    return body_motion(delta, a.mount, b.mount)


class Recovery(Tracker):
    """Leave all ordinary odometry, graph, gap and second-keyframe checks intact."""

    _rotated = False

    def _follow(self, frame):
        if (self.mode in ("rgbd", "stereo") and self._tracks is None
                and not self._broken and self.last is not None):
            try:
                self._tracks = ImageTracks(self.last, self.G)
            except (ValueError, cv2.error, np.linalg.LinAlgError):
                self._broken = True
                return
            # Freeze identities before any landmark loss. The other half
            # remains reserved for the independent continuity veto on retries.
            self._proposal = set(map(tuple, self._tracks.body[::2]))
        super()._follow(frame)

    def _split(self):
        tracks = self._tracks
        use = np.array([tuple(p) in self._proposal for p in tracks.body])
        for mask, n in ((use, len(self._proposal)), (~use, tracks.initial-len(self._proposal))):
            part = copy(tracks)
            part.initial = n
            part.body, part.pixels = tracks.body[mask], tracks.pixels[mask]
            if len(part.pixels) < .25*n or not _spread(part.pixels, part.gray.shape):
                raise ValueError("insufficient independent track support")
            yield part

    def _align(self, a, b, prior):
        if not self._rotated:
            return super()._align(a, b, prior)
        try:
            return _register(a, b, prior, self.baseline if self.mode == "stereo" else None)
        except (cv2.error, np.linalg.LinAlgError) as exc:
            raise ValueError("derotated registration failed") from exc

    def _bidirectional(self, ref, sample, prior, *, recovery=False):
        try:
            return super()._bidirectional(ref, sample, prior, recovery=recovery)
        except ValueError as exc:
            if (not recovery or ref is not self.last or self.mode not in ("rgbd", "stereo")
                    or str(exc) != "insufficient bidirectional image overlap"):
                raise
        proposal, reserved = self._split()
        try:
            pose = _pnp(proposal.body, proposal.pixels, proposal.K, proposal.gray.shape)
        except (cv2.error, np.linalg.LinAlgError) as exc:
            raise ValueError("prior fit failed") from exc
        guess = pose @ inverse(sample.mount)
        if not _within(guess, .35, .45):
            raise ValueError("visual prior outside local registration window")
        proposal.verify(guess, sample.mount)
        self._rotated = True
        result = super()._bidirectional(ref, sample, guess, recovery=True)
        proposal.verify(result, sample.mount)
        self._veto = reserved.verify(result, sample.mount)
        return result

    def _recover(self, sample, idx):
        try:
            pose = super()._recover(sample, idx)
            if self._rotated:
                self.recoveries[-1]["reserved_support"] = self._veto
            return pose
        finally:
            self._rotated = False


def _run(directory, mode, wrist, cls):
    meta, frames = read_recording(directory)
    tracker = cls(wrist, meta, mode)
    timing = []
    for frame in frames:
        sample = select(frame, mode)
        start = perf_counter()
        tracker.push(sample)
        timing.append(1000 * (perf_counter()-start))
    optimized = tracker.optimized()
    result = dict(sensor_sha256=meta["sha256"], tracked=len(tracker.seq), seq=tracker.seq,
                  failures=Counter(reason for _, reason in tracker.failures),
                  recoveries=tracker.recoveries,
                  accepted_edges=[[tracker.seq[i], tracker.seq[j]] for i, j in tracker.accepted_loops],
                  push_ms=dict(p50=float(np.median(timing)), p95=float(np.percentile(timing, 95)),
                               first_range_return=timing[26], maximum=max(timing)))
    return result, np.stack(tracker.poses), optimized


def evaluate(root):
    """Compare two trackers on the exact same locally generated practice bytes."""
    params = json.loads((root / "evaluation/parameters.json").read_text())
    if (params["layout"], params["case"], params["count"]) != ("practice", "S09", 41):
        raise ValueError("only the 41-frame S09 practice case is supported")
    data = Path("payload/data")
    wrist = Wrist(data / "models/arm/default.json",
                  data / "calibration/cameras/zed_mini.hand_eye.json", PLATE)
    runs = {(mode, kind): _run(root/mode, mode, wrist, cls)
            for mode in ("rgbd", "stereo")
            for kind, cls in (("production", Tracker), ("experiment", Recovery))}
    with np.load(root / "evaluation/truth.npz", allow_pickle=False) as archive:
        truth = archive["bodies"]
    report = dict(layout="practice", case="S09", seed=params["seed"], count=len(truth),
                  opencv=cv2.__version__, fps=params["fps"])
    for (mode, kind), (result, raw, optimized) in runs.items():
        if result["sensor_sha256"] != params["sensors"][mode]:
            raise ValueError("sensor digest changed")
        seq = np.asarray(result["seq"])
        for key, poses in (("raw", raw), ("optimized", optimized)):
            gauge = truth[seq[0]] @ inverse(poses[0])
            stats = _trajectory(truth[seq], poses, gauge, seq, len(truth))
            pos, angle = _pose_errors(truth[seq], gauge @ poses)
            stats["return_error"] = (dict(m=float(pos[seq == 26][0]), deg=float(angle[seq == 26][0]))
                                     if 26 in seq else None)
            result[key] = stats
        report.setdefault(mode, {})[kind] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1909)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with TemporaryDirectory(prefix="elesim-visual-recovery-") as tmp:
        root = Path(tmp) / "practice"
        capture(root, "practice", "S09", args.seed, 41)
        print(json.dumps(evaluate(root), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
