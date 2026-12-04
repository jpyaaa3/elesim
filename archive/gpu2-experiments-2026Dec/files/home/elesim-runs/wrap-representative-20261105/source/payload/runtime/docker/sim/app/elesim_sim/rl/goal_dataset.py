"""Reproducible representative-angle training and held-out Hugmap conditions.

Uses the packaged CAD candidate table, not approximate solutions reconstructed
from the paper. Section angles are totals. Mirrors, duplicate angle pairs and
alternative solutions for the same placement share one indivisible group.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .configs.loader import ConfigError, load_config

PARTITIONS = ("train", "validation", "test")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def candidate_key(row) -> str:
    return digest([round(float(v), 8) for v in row])


def split_signature(cfg) -> dict:
    h, a = cfg.start_pose.hugmap, cfg.arm
    return dict(linear_m=h.linear_m, mu_max=h.mu_max, min_bend_deg=h.min_bend_deg,
                radii=list(cfg.object.radius_choices()), n_seg=a.n_seg,
                bend_axis_sign=a.bend_axis_sign, linear_axis_sign=a.linear_axis_sign,
                roll_axis_sign=a.roll_axis_sign, bend_limit=a.limits.bend_per_node_rad,
                curl_limit=a.limits.curl_limit_per_node_rad,
                curl_weight=a.limits.theta1_curl_weight)


def grouped_rows(rows) -> list[list[int]]:
    """Connected components over same-placement OR same-angle equivalence."""
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        for tag, values in (("pose", row[:3]), ("angles", row[3:5])):
            key = (tag, *(round(float(v), 6) for v in values))
            if key in seen:
                parents[root(i)] = root(seen[key])
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    return sorted(groups.values(), key=lambda g: candidate_key(rows[g[0]]))


def farthest_representatives(rows, groups, count: int) -> list[int]:
    """Cover section-angle space, seeding each available C/S family once."""
    points = np.array([np.mean(rows[g, 3:5], axis=0) / 180 for g in groups])
    shapes = np.array([rows[g[0], 3] * rows[g[0], 4] > 0 for g in groups])
    selected = []
    for is_c in (False, True):
        ids = np.flatnonzero(shapes == is_c)
        if len(ids) and len(selected) < count:
            # A medoid-like seed prevents an extreme-angle outlier defining
            # the whole representative set; subsequent picks cover extremes.
            centre = np.median(points[ids], axis=0)
            selected.append(int(ids[np.argmin(((points[ids] - centre)**2).sum(1))]))
    while len(selected) < count:
        distance = ((points[:, None] - points[selected])**2).sum(2).min(1)
        distance[selected] = -1
        selected.append(int(np.argmax(distance)))
    return selected


def make_manifest(bank, *, seed=20261105, train_count=12, validation_count=8,
                  test_count=16) -> dict:
    if min(train_count, validation_count, test_count) < 1:
        raise ConfigError("all three split counts must be positive")
    rows = bank.rows
    built = {round(r * 2000, 6) for r in bank.cfg.object.radius_choices()}
    rows = rows[[round(v, 6) in built for v in rows[:, 0]]]
    groups = grouped_rows(rows)
    strata = defaultdict(list)
    for group in groups:
        # If an angle pair appears at several diameters it remains together.
        strata[tuple(sorted(set(rows[group, 0])))].append(group)
    rng = np.random.default_rng(seed)
    parts = {p: [] for p in PARTITIONS}
    summary = []
    for diameters, pool in sorted(strata.items()):
        n = len(pool)
        if n < 3:
            raise ConfigError(f"not enough independent groups for diameters {diameters}")
        nt = min(train_count, max(1, n // 2))
        remaining = n - nt
        nv = min(validation_count, max(1, remaining // 3))
        ne = min(test_count, remaining - nv)
        train = farthest_representatives(rows, pool, nt)
        holdout = rng.permutation([i for i in range(n) if i not in train]).tolist()
        picks = {"train": train, "validation": holdout[:nv], "test": holdout[nv:nv+ne]}
        for partition, ids in picks.items():
            for i in ids:
                group = pool[i]
                gid = digest(sorted(candidate_key(rows[j]) for j in group))
                for j in group:
                    for roll in (-np.pi/2, np.pi/2):
                        key = candidate_key(rows[j])
                        parts[partition].append(dict(
                            id=f"{key[:16]}_{'minus' if roll < 0 else 'plus'}90",
                            group_id=gid, row_key=key, row=rows[j].tolist(),
                            roll_rad=float(roll)))
        summary.append(dict(diameters_mm=list(diameters), available_groups=n,
                            train=nt, validation=nv, test=ne, unused=n-nt-nv-ne))
    result = dict(
        schema_version=1, algorithm="angle_farthest_then_random_group_holdout/v1",
        seed=int(seed), source_sha256=bank.source_sha256,
        filtered_rows_sha256=digest(bank.rows.tolist()),
        signature=split_signature(bank.cfg),
        provenance="Packaged tt.json CAD candidates; 12.pdf guides angle/family coverage. "
                   "The paper's new map.json is not supplied. No approach/lift certification.",
        partitions=parts, strata=summary)
    result["sha256"] = digest(result)
    return result


def load_partition(path, bank) -> tuple[dict, list[dict]]:
    value = json.loads(Path(path).expanduser().read_text())
    content = {k: v for k, v in value.items() if k != "sha256"}
    if value.get("schema_version") != 1 or value.get("sha256") != digest(content):
        raise ConfigError("Hugmap split digest/schema mismatch")
    if (value["source_sha256"] != bank.source_sha256
            or value["filtered_rows_sha256"] != digest(bank.rows.tolist())
            or value["signature"] != split_signature(bank.cfg)):
        raise ConfigError("Hugmap split source, filters or mechanism settings differ")
    row_lookup = {candidate_key(row): row for row in bank.rows}
    owners = {}
    equivalences = {}
    seen_ids = set()
    for part in PARTITIONS:
        for item in value["partitions"][part]:
            row = row_lookup.get(item["row_key"])
            if row is None or candidate_key(item["row"]) != item["row_key"]:
                raise ConfigError("Hugmap split contains an unknown candidate")
            if item["id"] in seen_ids or abs(abs(item["roll_rad"]) - np.pi/2) > 1e-6:
                raise ConfigError("Hugmap split has duplicate IDs or invalid roll")
            seen_ids.add(item["id"])
            for key in (item["group_id"], item["row_key"]):
                if key in owners and owners[key] != part:
                    raise ConfigError("Hugmap split leaks groups across partitions")
                owners[key] = part
            for tag, values in (("pose", row[:3]), ("angles", row[3:5])):
                key = (tag, *(round(float(v), 6) for v in values))
                if key in equivalences and equivalences[key] != part:
                    raise ConfigError("Hugmap split leaks placements or angles")
                equivalences[key] = part
    selected = value["partitions"][bank.cfg.start_pose.hugmap.partition]
    if not selected:
        raise ConfigError("Hugmap split partition is empty")
    return value, selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--overlay", action="append", default=[])
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--train-count", type=int, default=12)
    parser.add_argument("--validation-count", type=int, default=8)
    parser.add_argument("--test-count", type=int, default=16)
    args = parser.parse_args(argv)
    from .hugmap import HugmapGoals
    from .scene import resolve_bundle_dir
    cfg = load_config(args.config, overlays=args.overlay, overrides=[
        *args.overrides, "start_pose.hugmap.dataset_path=''"
    ]).resolved_for_curriculum()
    bank = HugmapGoals(cfg, resolve_bundle_dir(cfg), "cpu")
    manifest = make_manifest(bank, seed=args.seed, train_count=args.train_count,
                             validation_count=args.validation_count, test_count=args.test_count)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    # An accidental repeated preparation must not change a running experiment.
    with out.open("x") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps({"path": str(out), "sha256": manifest["sha256"],
                      "conditions": {p: len(v) for p, v in manifest["partitions"].items()},
                      "strata": manifest["strata"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
