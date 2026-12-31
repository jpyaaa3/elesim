"""Counterfactual sensitivity of each recorded update to unmatched events."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np

from .go2_gen2_train import episode, gradient, digest, read, verify, require
from ..experiments.go2_robust_actor import CHANNELS


def partition(batch):
    # Retain the same Gram matrix, state distribution and critic targets.
    groups = defaultdict(dict)
    modified = []
    for c, data in batch:
        if data["empty"]:
            modified.append((c, data))
            continue
        spec = c["robust"]
        counters = Counter()
        adv = data["advantage"].copy()
        modified.append((c, dict(data, advantage=adv)))
        for i, option in enumerate(data["options"]):
            ch = int(option[1])
            key = (spec["noise"], ch, counters[ch])
            counters[ch] += 1
            sign = spec["sign"]
            require(sign in (-1, 1) and sign not in groups[key], "duplicate decision")
            groups[key][sign] = (adv, i, option)
    count = unmatched = paired = gap = 0
    for members in groups.values():
        count += len(members)
        if len(members) == 1:
            a, i, _ = next(iter(members.values()))
            unmatched += 1
            gap += abs(a[i])
            a[i] = 0.
        else:
            a, i, x = members[1]
            b, j, y = members[-1]
            require(abs((x[2]-x[3])/x[4]+(y[2]-y[3])/y[4]) < 1.e-10, "noise mismatch")
            paired += abs(a[i]-b[j])
    return modified, dict(count=count, unmatched=unmatched, abs_unmatched=float(gap),
                          abs_paired=float(paired))


def audit(job, branch):
    require(verify(job)["accepted"], "invalid source")
    folder = job/"work/trials"
    out = folder/"results"
    ledger = json.loads((out/(branch+".json")).read_text())
    parent = folder/"zero.npz"
    results = []
    for k, block in enumerate(ledger):
        w, v, u = read(parent, block["from_sha256"])
        require(u == k, "parent")
        batch = []
        for item in block["trajectories"]:
            path = out/(item["name"]+".npz")
            require(digest(path) == item["sha256"], "changed trajectory")
            with np.load(path) as z:
                batch.append((json.loads(str(z["case"])), episode(z, w, v)))
        reduced, row = partition(batch)
        original, critic, stats = gradient(batch, w, v)
        parent = out/f"{branch}-v{k+1}.npz"
        actual, actual_v, version = read(parent, block["to_sha256"])
        require(version == k+1, "version")
        for a, b in [(original, actual), (critic, actual_v), (stats, block["statistics"])]:
            np.testing.assert_allclose(a, b, rtol=1.e-9, atol=1.e-9)
        alt, alt_v, _ = gradient(reduced, w, v)
        np.testing.assert_array_equal(alt_v, critic)
        aligned, aligned_v, _ = gradient([(dict(c, credit_mode="same_tick"), d)
                                           for c, d in batch], w, v)
        np.testing.assert_array_equal(aligned_v, critic)
        def cosine(x, y):
            norm = np.linalg.norm(x)*np.linalg.norm(y)
            return float((x*y).sum()/norm) if norm else None
        row.update(update=version, cosine=cosine(original-w, alt-w),
                   aligned_cosine=cosine(aligned-w, alt-w),
                   relative_change=float(np.linalg.norm(original-alt)/np.linalg.norm(original-w)),
                   channel_cosine={n:cosine(x, y) for n,x,y in zip(CHANNELS,original-w,alt-w,strict=True)})
        results.append(row)
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = {t:audit(root/("jobs-"+t)/"optimized",t)
            for s in ("226101","226102") for t in ("nom"+s,"dr"+s)}
    target = root/"option-sensitivity-aligned.json"
    text = json.dumps(data, allow_nan=False, indent=2)
    if target.exists():
        require(target.read_text() == text, "conflicting result")
    else:
        target.write_text(text)
    for tag, rows in data.items():
        for r in rows:
            print(tag,r["update"],r["unmatched"],r["count"],round(r["cosine"],3),
                  round(r["relative_change"],3),[k for k,x in r["channel_cosine"].items()
                                                  if x is not None and x < 0])
