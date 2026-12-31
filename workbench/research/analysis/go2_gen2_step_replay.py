"""Independent full-pair actor update replay, without the training credit or gradient code."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np


def require(condition, why):
    if not condition:
        raise ValueError(why)


def load(path, expected):
    require(sha256(path.read_bytes()).hexdigest() == expected, "digest "+path.name)
    return np.load(path, allow_pickle=False)


def fit(x, target):
    # Solve regularized least squares by augmented SVD, avoiding normal equations.
    k = x.shape[1]
    return np.linalg.lstsq(np.vstack((x, np.sqrt(2)*np.eye(k))),
                           np.r_[target, np.zeros(k)], rcond=None)[0]


def repeat(folder, tag, step):
    out = folder/"results"
    ledger = json.loads((out/(tag+".json")).read_text())[step-1]
    require(ledger["batch"] == step-1 and ledger["steps"] == 25600, "budget")
    initial = folder/"parent.npz"
    start = 0
    if initial.exists():
        with load(initial,json.loads((out/(tag+".json")).read_text())[0]["from_sha256"]) as source:
            start = int(source["updates"])
            require(start>0, "invalid starting update")
    else:
        initial = folder/"zero.npz"
    version = start+step
    parent = initial if step == 1 else out/f"{tag}-v{version-1}.npz"
    with load(parent, ledger["from_sha256"]) as weights:
        actor, value = weights["actor"], weights["critic"]
        require(int(weights["updates"]) == version-1, "parent version")
    pairs = defaultdict(dict)
    ticks = 0
    for record in ledger["trajectories"]:
        name = record["name"]
        with load(out/(name+".npz"), record["sha256"]) as raw, np.load(out/(name+".credit.npz")) as data:
            c = json.loads(str(raw["case"]))
            options = raw["rl_options"]
            reward = data["reward"]
            ticks += len(reward)
            require(c["branch"] == tag and c["credit_mode"] == "same_tick"
                    and c["train_block"] == step-1 and c["name"] == name, "training case")
            require(not str(raw["fault"]) and len(options) and len(reward) == c["n"]+c["tail"]
                    and len(raw["write"]) == len(reward) == record["steps"], "full pairs only")
            require(abs(sum(reward)-record["reward"]) < 1e-9, "episode total")
            noise, sign = c["robust"]["noise"], c["robust"]["sign"]
            require(sign not in pairs[noise], "duplicate sign")
            pairs[noise][sign] = (options, reward, raw["rows"][:,56:59])
    require(ticks == ledger["steps"], "tick count")
    samples = defaultdict(list)
    unmatched = 0
    for pair in pairs.values():
        require(set(pair) == {1,-1}, "incomplete exploration pair")
        np.testing.assert_array_equal(pair[1][2],pair[-1][2])
        for sign in (1,-1):
            opts, rewards, _ = pair[sign]
            other, alternate, _ = pair[-sign]
            for ch in range(len(actor)):
                mate = other[other[:,1] == ch]
                for j,o in enumerate(opts[opts[:,1] == ch]):
                    t = int(o[0])
                    x = o[7:]
                    target = rewards[t:].sum()
                    if j < len(mate):
                        b = mate[j]
                        opposite = alternate[int(b[0]):].sum()
                        delta = target-opposite-(x-b[7:]) @ value[ch]
                    else:
                        delta = target-alternate[t:].sum()
                        unmatched += 1
                    samples[ch].append((x,target,delta/2,o[2]-x@actor[ch],o[4]))
    stats = []
    for ch in range(len(actor)):
        if not samples[ch]:
            stats.append([0.]*4)
            continue
        x,y,a,n,sigma = map(np.asarray,zip(*samples[ch]))
        value[ch] = (value[ch]+fit(x,y))/2
        rms = lambda q: np.linalg.norm(q)/np.sqrt(q.size)
        shift = fit(x,n*a/max(1,rms(a)))
        ratio = x@shift/sigma
        bound = max(1,rms(ratio)/.22,np.max(np.abs(ratio))/.44)
        actor[ch] += shift/bound
        stats.append([len(y),np.mean(y),np.mean(abs(a)),.5*rms(ratio/bound)**2])
    np.testing.assert_allclose(stats, ledger["statistics"],atol=1.e-9,rtol=1.e-9)
    with load(out/f"{tag}-v{version}.npz", ledger["to_sha256"]) as saved:
        require(int(saved["updates"]) == version, "version")
        errors = {key:float(abs(saved[key]-v).max()) for key,v in (("actor",actor),("critic",value))}
        require(errors["actor"] < 1.e-10 and errors["critic"] < 1.e-9, "weight mismatch")
    return dict(tag=tag, update=version, ticks=ticks, options=sum(map(len,samples.values())),
                unmatched=unmatched, max_error=errors, sha256=ledger["to_sha256"])


if __name__ == "__main__":
    print(json.dumps(repeat(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))))
