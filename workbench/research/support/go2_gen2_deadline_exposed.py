"""Admit the original v10 controls only after the 1189 panel became public."""
from ..analysis import go2_gen2_deadline_fresh_report as screen
from .go2_gen2_deadline_fit import require

INPUT = "9e5f158dccc4ead11af6bece09f9ccfd2ee699bfd0da0e3699994636ad5bec53"
REVIEW = "916561e8305edfca0cada01e4f5222bb876615b124385d060a246957317b0f97"


def exposed(base):
    receipt = screen.read(base/"v2-deadline968/v2-control118910/result.json")
    require(receipt["review"] == REVIEW and receipt["state"] == "verified"
            and receipt["code"] == 0, "unverified exposure")
    _, _, records = screen.collect(base, late_pin=INPUT)
    first = records[226101]
    require(first["first"] == "reject" and not first["missing"] and len(first["rows"]) == 16
            and not records[226102]["rows"], "not the rejected public 1189 draw")
    return first["rows"]
