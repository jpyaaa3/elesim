"""Isolate public comparisons while preserving the frozen campaign verdict."""
from .go2_gen2_deadline_campaign import summary


def review(plan, scores):
    """scores must verify the receipts of this pair before returning its rows."""
    results = {}
    for mode in plan["modes"]:
        try:
            results[mode] = summary({"modes": [mode]}, scores)[mode]
        except Exception as exc:
            # Each candidate needs both boards. Never infer a pass from a subset.
            results[mode] = dict(decision="incomplete", pairs={},
                                 error=f"{type(exc).__name__}: {exc}")
    return results
