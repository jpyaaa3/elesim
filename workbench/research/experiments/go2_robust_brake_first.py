"""Preserve the XC interventions while training the brake before the walk."""
from .go2_robust_crossed_plan import crossed


def brake_first(root, seed, randomized, initial):
    original = crossed(root, seed, randomized, initial)
    rows = []
    for block, budget in enumerate((76064, 94864)):
        for case in original:
            if case["train_block"] != 1-block:
                continue
            if case["train_budget"] != budget:
                raise ValueError("XC block budget changed")
            sign = int(case["robust"]["sign"] == 1)
            name = f'{case["branch"]}-b{block}-p{case["train_slot"]}-s{sign}'
            rows.append(dict(case, train_block=block, name=name))
    return rows
