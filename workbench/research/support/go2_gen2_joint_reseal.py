"""Quarantine the six disclosed A batches after the joint413 stop."""
from ..analysis.go2_gen2_stage_two_admission import _registration
from ..analysis.go2_robust_acceptance_registry import checked_path, read, require
from . import go2_gen2_bound_reseal as bound
from . import go2_gen2_field_reseal as field
from . import go2_gen2_second_reseal as seal

REGISTRATION = "185eab3cfc343574c9ce16cc39b75a1d2490963a34c3388b7e211edbabed0c21"
APPROVAL = "593168bc2f8bcdbb48ec24c3d30898672e78d0bfb6d52ee08d9e6e3432de9caa"
DEVELOPMENT = "5003c53a8afcf66d37c5bb60134940349cd91740a2ce3b1a766af29f15984a40"
RESULT = "9b882cc9cba1981f964110f4f3fc28e34d41dee1eb9bb99976eb852ace987afc"
OPENED = (*bound.OPENED, "dev2Aload_arm1")
HALF = ("f40b9b2a45e584d8dd96e126f3ef63b21d996ec2d25de951149b552e3ef1692a",
        "7017d7364ba1c975b7f8219f6183e682f7aafff83487a134bce5bbbedcb5bf48")
HALF_PANEL = ("b2acec106ca8b6980ae2e7a654b2e34eccad0bd3bb0ce71f81c3c6d195db5d72",
              "a174dd966e3c36050a8bc47e406ec070075697c406f4aef3c46474c3fe3a3106")
UPPER_PANEL = ("8171db56ac783da943993eeb3903b94da29397c7a9e72b64e1133c5a0bb28088",
               "096e0e4310b16e6df206c2e3891c79519b37e4b8fd82027a2ea50dd86e612c05")


def _stopped(previous):
    selector = previous/"select"
    require(not selector.is_symlink(), "indirect selector")
    auth = read(checked_path(selector, "approval.json", APPROVAL))
    old = read(checked_path(previous, "registration.json", REGISTRATION))
    result = read(checked_path(selector, "development-06.json", DEVELOPMENT))
    require(read(checked_path(selector, "result.json", RESULT)) == dict(
        approval=APPROVAL, streams=[3, 3], promote=False, paired_and_retained=False),
        "study not stopped")
    prior = old["reseal"]
    require(prior["attempt"] == 3 and prior["previous_sha256"] == bound.REGISTRATION
            and tuple(prior["replaced"]) == bound.OPENED
            and prior["previous_reseal"]["previous_sha256"] == field.REGISTRATION
            and all(x["new_sha256"] == old["splits"]["A"][k] and x["seed"] == 2700321
                    and x["old_sha256"] in old["history"]["regression"]
                    for k, x in prior["replaced"].items()), "lost prior exposure")
    require(auth["registration_sha256"] == result["registration_sha256"] == REGISTRATION
            and auth["screen"] == "joint413arm" and auth["eligible"] is True
            and auth["promote"] is result["promote"] is result["paired_motion"] is False
            and result["approval_sha256"] == APPROVAL and result["stop"] is True
            and result["eligible_for_B"] is False and result["next_trial"] is None
            and result["weights"] == auth["weights"] and result["bundle"] == auth["screen_bundle"]
            and result["gpu_uuid"] == auth["gpu_uuid"]
            and result["retention_sha256"] == auth["retention_sha256"] == field.RETENTION,
            "different stopped run")
    original = _registration(previous, auth)
    todo = list(original)[len(OPENED):]
    a, b = result["splits"]["A"], result["splits"]["B"]
    require(tuple(result["inputs"]) == tuple(original)[:6] == OPENED
            and result["unexecuted"] == todo and len(todo) == 18
            and a["executed"] == 48 and a["missing"] == 48 and a["stop"] is True
            and b["executed"] == 0 and b["missing"] == 96 and b["stop"] is False
            and set(a["seeds"]) == {"226101", "226102"}, "different exposure prefix")
    key = "A-load_arm-WQ-1"
    for score in a["seeds"].values():
        require(score["passed"] == 47 and score["reject"] is True and score["lost"] == []
                and score["action"] == "rollback" and score["unsafe"] == [key]
                and score["failed"] == [dict(name=key, tick=624, reason="home100")],
                "different stand failure")
    for name in todo:
        seal._unused(previous, selector, name)
        extra = previous/(name+"-verified.json")
        require(not extra.exists() and not extra.is_symlink(), "unrecorded exposure")
    return auth, old, original, result


def inventory(previous, *, extra):
    """Exclude the two mass probes and the matched 250 g and 500 g recovery panels."""
    plans = {k: dict(v) for k, v in extra.items()}
    require(set(HALF_PANEL) <= set(plans["regression"].values()),
            "missing public half-step panel")
    require(set(UPPER_PANEL) <= set(plans["regression"].values()),
            "missing public upper-bound panel")
    for index, pin in enumerate(HALF):
        path = previous/f"half573{index}/plans/d2.json"
        require(plans["regression"].setdefault(path, pin) == pin, "unexpected probe identity")
    return bound._inventory(previous, _stopped(previous), plans, OPENED, 4, DEVELOPMENT)


def register(out, *, previous, extra, verify_pin=None):
    return bound._register(out, previous, extra, verify_pin, inventory, OPENED, 2700421)
