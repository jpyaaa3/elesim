"""Keep mesh validation and texture baking off the Pilot interpreter."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import math
import multiprocessing
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ExportJob:
    directory: Path
    level: str
    placement: list[float]
    retry: dict | None
    revision: str | None
    inputs: dict | None
    inspection: bool = False

    @property
    def destination(self):
        return self.directory / ('environment-filtered' if self.retry else 'environment')

    def build(self):
        from elesim_protocol.environment_artifact import EnvironmentArtifact
        from .reconstruct import reconstruct

        if self.retry:
            path = self.directory/'environment'/'bundle'/'scene.json'
            if EnvironmentArtifact.load(path, expected_frame="world").revision != self.revision:
                raise ValueError("original environment changed since the proposal")
        x, y, z, yaw_deg = self.placement
        a = math.radians(yaw_deg)
        c, s = math.cos(a), math.sin(a)
        transform = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]])
        report = reconstruct(self.directory/'sensors', self.directory/'map', self.destination,
                             world_from_map=transform, alignment='operator-xyz-yaw-' + self.level,
                             hold_out=0, min_patch_area=self.retry['min_area_m2'] if self.retry else 0.,
                             expected_inputs=self.inputs, expected_patches=self.retry,
                             inspection='rgbd' if self.inspection else None,
                             optional_inspection=self.inspection)
        # Leave per-view data and geometry on disk. Only send the receipt to Pilot.
        keys = ('scene', 'revision', 'input_sha256', 'patches', 'observed_area_fraction')
        if self.inspection:
            keys += ('inspection',)
        return {k: report[k] for k in keys}


def _build(job, channel):
    with closing(channel):
        try:
            import cv2
            cv2.setNumThreads(1)
            result = job.build()
        except Exception as exc:
            channel.send((None, str(exc)[:256] or type(exc).__name__))
        else:
            channel.send((result, ''))


def run_export(job: ExportJob, cancelled):
    # Fork would inherit a running DDS participant and native library locks.
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_build, args=(job, child), name='slam-export', daemon=True)
    try:
        process.start()
        child.close()
        while not cancelled.is_set():
            if parent.poll(.05):
                try:
                    result, error = parent.recv()
                except EOFError as exc:
                    raise RuntimeError('SLAM export worker closed without a result') from exc
                if error:
                    raise RuntimeError(error)
                return result
            if not process.is_alive() and not parent.poll():
                raise RuntimeError(f'SLAM export worker stopped (exit {process.exitcode})')
        raise RuntimeError('SLAM export cancelled')
    finally:
        parent.close()
        child.close()
        if process.pid is not None:
            process.join(.1)
            if process.is_alive():
                process.terminate()
                process.join(.3)
            if process.is_alive():
                process.kill()
                process.join()
        process.close()
