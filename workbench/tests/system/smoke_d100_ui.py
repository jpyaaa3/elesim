"""Drive ordinary D100 Hug 179 through the real UI, Pilot and a Genesis Sim fixture.

Run with the installed developer attachment, using a fresh evidence directory:
python3 -m workbench.tests.system.smoke_d100_ui --output workbench/evidence/generated/hug-ui-01
"""
from __future__ import annotations

import json

from .first_motion import main, run_scenario

# Frozen independently of the generator to catch a changed or uncorrected path.
CLOSURE_SHA256 = "e8fdad96808c6d3911ec1b1d70165e4cb70357d9b10c5de8d1662cbe68c7ecc4"
# Full 2,001 x 4 signed little-endian int64 targets before suppressing duplicate
# writes in Jetson's 1 Mbps serial test, run 8d88d8809001.
TICKS_SHA256 = "8e2230c04122e3f51227ac1b96dc6d34e2dcf55f4ca87fc236e8ab1628e2fa3b"


def _sim(output, settings):
    # Keep Genesis imports outside every other role, including Sim's ROS child.
    from .hug_sim_scene import run
    run(output, settings)


def _ui(output, settings):
    from .hug_ui_driver import run_hug_ui

    system = settings.system_id
    data = json.loads((output / "ready.json").read_text())
    result = run_hug_ui(settings, ui_id=system + "-ui", pilot_id=system + "-pilot",
                        target_xyz=data["target_xyz"])
    (output / "ui.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


def _check(ui, sim):
    playback, evaluation = sim["timed_arm"], sim["evaluation"]
    assert sim["first_motion"] == {"operation": "start_hug", "id": playback["id"]}, sim["first_motion"]
    assert ui["ack"]["plan_id"] == playback["id"] == evaluation["id"], (playback, evaluation)
    assert playback["state"] == "completed" and playback["tick"] == evaluation["tick"] == 2000, playback
    assert sim["count"] == 2001 and sim["plan_sha256"] == CLOSURE_SHA256, sim["plan_sha256"]
    assert sim["ticks_sha256"] == TICKS_SHA256, sim["ticks_sha256"]
    # Telemetry is latest-only. Verify even the samples the Pilot never received.
    linear, angular = sim["peak_stand_rms"]
    assert linear <= .01 and angular <= .05, sim["peak_stand_rms"]
    errors = sim["max_error"]
    assert len(errors) == 4 and all(0 <= value <= bound for value, bound in
                                    zip(errors, (.008, .12, .12, .12))), errors
    # Match the live parent workflow's hold test. The Sim evaluator owns
    # clearance, slip, contact-face validity and fault accounting.
    assert evaluation["success"] is True and evaluation["hold_s"] >= 5., evaluation
    assert ui["status"]["sim_hold"] == dict(success=True, hold_s=evaluation["hold_s"])
    assert f"Sim hold passed ({evaluation['hold_s']:.2f} s)" in ui["rendered_summary"], ui


def run(output, *, sros2=False):
    system, sim = run_scenario(output, __spec__.name, "hug", sros2=sros2)
    ui = json.loads((output / "ui.json").read_text())
    _check(ui, sim)
    print(json.dumps(dict(system=system, request=ui["request"], phases=ui["phases"],
                          first_motion=sim["first_motion"], timed_arm=sim["timed_arm"],
                          evaluation=sim["evaluation"], max_error=sim["max_error"],
                          plan_sha256=sim["plan_sha256"]), indent=2))


if __name__ == "__main__":
    main(__doc__, run, _sim, _ui)
