"""Summarize audited public development rows only. Never a release decision."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
from statistics import median

from .go2_robust_acceptance_registry import require, read, fingerprint


GROUPS = {"legacy": ("xe01", "xe02", "xe03", "xe04"),
          "aligned": ("xe01", "xf01", "xf02", "xf03"),
          "second": ("xe05", "xe06", "xe07", "xe08"),
          "settle1": ("zu01", "zu02", "zu03", "zu04"),
          "settle2": ("zu05", "zu06", "zu07", "zu08"),
          "phase1": ("zv01", "zv02", "zv03", "zv04"),
          "phase2": ("zv05", "zv06", "zv07", "zv08"),
          "refit": ("xv05", "xv06", "xv07", "xv08"),
          "brake-first": ("xv01", "xv02", "xv03", "xv04")}
ROLES = ("off", "nominal", "dr")


def summarize(rows):
    require(len(rows) == 20 and len({c["name"] for c in rows}) == 20, "missing public case")
    result = {}
    for role in ROLES:
        paired = Counter()
        tracking, stable, recovered, lost = [], [], [], []
        for row in rows:
            require(set(row["scores"]) == set(ROLES), "missing actor")
            base, actor = (row["scores"][key] for key in ("off", role))
            change = int(actor["passed"]) - int(base["passed"])
            if change:
                (recovered if change > 0 else lost).append(row["name"])
            else:
                paired["both_pass" if actor["passed"] else "both_fail"] += 1
            if actor["passed"] and base["passed"]:
                tracking.append(actor["tracking_error"] - base["tracking_error"])
                stable.append(actor["stable_tick"] - base["stable_tick"])
        result[role] = dict(passes=paired["both_pass"] + len(recovered), recovered=recovered,
                            lost=lost, both_pass=paired["both_pass"], both_fail=paired["both_fail"],
                            median_shared_tracking_delta=median(tracking) if tracking else None,
                            median_shared_stable_delta=median(stable) if stable else None)
    return result


def score(pass_flag, motion):
    require(type(pass_flag) is bool and (not pass_flag or motion["status"] == "PASS"), "invalid score")
    return dict(passed=pass_flag, **{k: motion[k] for k in
                ("reason", "stable_tick", "tracking_error", "roll", "pitch", "sha256") if k in motion})


def public(root, group):
    first, *rest = GROUPS[group]
    paths = [root/first/"checks/assessment.json", *(root/j/"checks/domains.json" for j in rest)]
    cases = read(paths[0])["rows"]
    require(len(cases) == 18, "incomplete first batch")
    rows = []
    for i in range(6):
        selected = [c for c in cases if c["condition"] == str(i)]
        require(len(selected) == 3, "missing comparison")
        scores = {c["role"].split("-")[0]: score(c["status"] == "PASS", c) for c in selected}
        rows.append(dict(name=f"vc11-{i}", scores=scores))
    for path, size in zip(paths[1:], (7, 2, 5), strict=True):
        result = read(path)
        require(len(result["rows"]) == size, "missing public domain")
        for row in result["rows"]:
            rows.append(dict(name=row["condition"], scores={
                key: score(s["passed"], s["motion"]) for key, s in row["scores"].items()}))
    return dict(group=group, sources={str(p.relative_to(root)): fingerprint(p) for p in paths},
                summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    result = public(args.root, args.group)
    (args.root/"checks"/f"public-{args.group}.json").write_text(
        json.dumps(result, allow_nan=False, indent=2)+"\n")
    print(json.dumps(result["summary"], allow_nan=False, indent=2))
