"""Compare Genesis CPU timings for the fixed Go2 + ZED Mini replay fixture.

Each row holds base position and quaternion, 32 positions, 32 velocities
and three net force components for each of 46 links. The four substeps
each launch 14 kernels in this fixture. A changed model needs a new layout.
Only scene.step is timed. The caller supplies two runs of the same tape.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def _replay(prefix, reference, block):
    observed = np.load(prefix.with_name(prefix.name + "-state.npy"), allow_pickle=False)
    if reference.shape != observed.shape or reference.dtype != observed.dtype:
        raise ValueError("replay state layout changed")
    for i, (expected, actual) in enumerate(zip(reference, observed)):
        if expected.tobytes() != actual.tobytes():
            raise ValueError(f"observation differs at step {i}")
    data = json.loads(prefix.with_name(prefix.name + "-time.json").read_text())
    ticks = np.asarray(data["times"])
    n = len(reference) - 1
    if (ticks.shape != (n, 3) or ticks.dtype.kind not in "fiu" or not np.isfinite(ticks).all()
            or not np.array_equal(ticks[:, 0], np.arange(1, n+1)) or np.any(ticks[:, 2] <= 0)):
        raise ValueError("invalid step numbers or durations")
    flags = ticks[:, 1]
    first = flags[0]
    if first not in (0, 1) or not np.array_equal(flags, (first + np.arange(n)//block) % 2):
        raise ValueError("expected alternating timing blocks")
    counts = data["counters"]
    if (len(counts) != 3 or any(type(x) is not int or x < 0 for x in counts)
            or counts[0] == 0 or sum(counts) != 56 * int(flags.sum())):
        raise ValueError("expected 56 kernel calls per experimental step and at least one hit")
    return flags.astype(bool), ticks[:, 2], counts


def compare(states: Path, first: Path, second: Path, *, block=25, warmup=200):
    """Both replays use the same tape. Opposite blocks pair the same input step."""
    reference = np.load(states, allow_pickle=False)
    if (reference.ndim != 2 or reference.shape[1] != 209 or reference.dtype != np.float32
            or not np.isfinite(reference).all()):
        raise ValueError("expected finite Go2 pose, joint and contact observations")
    n = len(reference) - 1
    if block < 1 or not 0 <= warmup < n or n % (2*block) or warmup % (2*block):
        raise ValueError("use whole pairs of blocks")
    active, a, counts_a = _replay(first, reference, block)
    opposite, b, counts_b = _replay(second, reference, block)
    if np.any(active == opposite):
        raise ValueError("replays must use opposite blocks")
    baseline = np.where(active, b, a)[warmup:]
    candidate = np.where(active, a, b)[warmup:]

    def summary(ms):
        return dict(zip(("p50", "p95", "p99", "max"), np.percentile(ms, [50, 95, 99, 100]).tolist()))

    return dict(verified_steps=n, timed_pairs=n-warmup, kernel_counts=[counts_a, counts_b],
                baseline_ms=summary(baseline), candidate_ms=summary(candidate),
                faster_steps=int(np.sum(candidate < baseline)),
                median_saving_ms=float(np.median(baseline-candidate)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed", type=Path, help="recorded state .npy including initial observation")
    for name in ("first", "second"):
        parser.add_argument(name, type=Path, help="replay prefix before -time.json and -state.npy")
    options = parser.parse_args(argv)
    print(json.dumps(compare(options.observed, options.first, options.second), indent=2))


if __name__ == "__main__":
    main()
