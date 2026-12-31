"""Exercise release alignment, force threshold and contact interruption."""
import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_stance_drift import paired, peak


def sample():
    rows = np.zeros((10, 59))
    rows[:, 0] = np.arange(len(rows))
    rows[:, 11] = 50.
    rows[3, 11] = 5.
    rows[1, 47] = 1.
    rows[4:, 47] = .1
    rows[-1, 47:49] = [.103, -.004]
    z = dict(rows=rows, write=np.zeros((9, 19)), release_offset=3,
             robust_phase=np.array(["walk"]*2+["transfer"]*6+["settle"]))
    return z, dict(brake_slip_mm=5., release=2, sha256="a"*64, passed=True,
                   initial_hash="init", environment_hash="env", command_hash="cmd")


def test_peak_on_last_response_and_new_stance():
    z, score = sample()
    result = peak(z, score)
    assert result["leg"] == "FR" and result["phase"] == "settle"
    assert (result["begin"], result["peak"], result["end"], result["settle"]) == (2, 7, 7, 6)
    assert result["displacement_mm"] == pytest.approx([3., -4.])
    assert result["min_N"] == 50.


def test_first_write_after_request_permitted():
    a, score = sample()
    b, _ = sample()
    b["write"][2, 7] = 1.
    b["rows"][-1, 47:49] = [.1, .011]
    report = paired(a, b, score, dict(score, brake_slip_mm=11.))
    assert report["delta"] == pytest.approx(6.)


@pytest.mark.parametrize("field", ["command_hash", "environment_hash", "initial_hash", "release"])
def test_different_command(field):
    z, score = sample()
    with pytest.raises(ValueError, match="different brake input"):
        paired(z, z, score, {**score, field: 3})


@pytest.mark.parametrize("field,k", [("rows", 2), ("write", 1)])
def test_different_prefix(field, k):
    z, score = sample()
    other, _ = sample()
    other[field][k, 7] = 1
    with pytest.raises(ValueError, match="release state"):
        paired(z, other, score, score)


def test_missing_stance_or_unverified_value():
    z, score = sample()
    with pytest.raises(ValueError, match="different stance"):
        peak(z, dict(score, brake_slip_mm=0.))
    z["rows"][:, 11] = 0.
    with pytest.raises(ValueError, match="no loaded"):
        peak(z, score)
