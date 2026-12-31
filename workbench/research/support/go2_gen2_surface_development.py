"""Drive and floor allocation for future stage-three development only.

Do not regenerate a signed public or training case with this function.
All allocation decisions use the nominal command, before any rollout.
"""
from .go2_gen2_surface_commands import case_for
from .go2_gen2_surface_plan import surface_for
from .go2_gen2_surface_unloaded import _record


def drive(*, seed, split, stratum, index, key):
    """Preserve the driving phase when the first dwell misses its boundary."""
    args = dict(seed=seed, split=split, stratum=stratum, index=index, key=key)
    row = case_for(**args)
    spec = row["gen2_surface"]
    # At 0.35 m/s a lateral 80-tick chord barely clears the Home footprint.
    # The center can first cross the boundary on the reversal tick itself.
    # Add one complete 48-tick gait period, still in the 80–134 tick band,
    # and place the plane using the new chord. Leave the second dwell intact.
    if (stratum == "friction_reverse" and key[0] in "AD"
            and row["switch"][0][0] == 80 and spec["before"] != spec["after"]):
        at, target = row["switch"][0]
        row = dict(row, switch=[[at+48, target]], n=row["n"]+48,
                   gen2_surface=surface_for(**args, first_ticks=at+48))
    # Check every layout analytically. No new draw after a bad assignment.
    _record(dict(row, name="drive", scene="pending", path="D2", arm_diagnostics=True))
    return row
