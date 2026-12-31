"""Derive the toe259f and level259f D2 workers from their public trial bytes."""
from hashlib import sha256


# v2-support260/base259.py selects gap257 for toe and support260 for level.
SOURCES = {
    "toe259f": "faee6cb20f645a99a0505817a9772d5dda6c479f4bd8f0bf697ea53e108953bc",
    "level259f": "4c239685d410f51895ad40af25b7a5b1746d9e7dd67dcc698c44a4587dc639eb",
}
_RAMP = b"""            if age>=0 and hasattr(finish,'ramp_factor'):
                if getattr(finish,'departing',None) is not None:
                    finish.observe_release(age,sensed)
                actual=last*finish.ramp_factor(age)
"""

# The filter observes all 100 Hz ramp samples. CTS still consumes only even
# physical ticks. At age 24 the original zero command owns the landing handoff.
_RESERVE = b"""                if path == 'D2' and age < 24 and last[0] > 0. and last[1] == 0. and last[2] != 0.:
                    if age == 0:
                        from go2_gen2_brake_reserve import BrakeReserve
                        reserve = BrakeReserve(gait.ref['feet'])
                    actual = reserve.command(age, sensed, actual)
"""


def trial(source: bytes, tag: str) -> bytes:
    """Return a single-stop worker with its original observation and dispatch clocks."""
    if (not isinstance(source, bytes) or not isinstance(tag, str) or tag not in SOURCES
            or sha256(source).hexdigest() != SOURCES[tag]):
        raise ValueError("different brake reserve trial or support controller")
    before, ramp, after = source.partition(_RAMP)
    if not ramp or _RAMP in after or not after.startswith(b"            if restart_mode:\n"):
        raise ValueError("unexpected CTS brake dispatch")
    return before + ramp + _RESERVE + after
