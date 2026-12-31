import pytest

from workbench.tests.research.support.preview_sign_reference import compare_sign_sweep


def test_compare_empty_groups(tmp_path):
    result = compare_sign_sweep(tmp_path)
    assert result["b_pitch_positive"]["count"] == result["b_pitch_negative"]["count"] == 0
    assert result["recommendation"] == ""


@pytest.mark.parametrize("positive, negative, expected", [(.5, .7, "+0.05"), (.7, .5, "-0.05")])
def test_recommendation_lower_v_rms(tmp_path, positive, negative, expected):
    for sign, error in (("bp05", positive), ("bn05", negative)):
        run = f"exp_gaze_preview_{sign}_neutral_forward_001"
        # The sweep discovers summaries, then recomputes RMS from visible camera rows.
        (tmp_path / f"{run}_summary.json").write_text("{}")
        (tmp_path / f"{run}_walking.csv").write_text("wall_time_s,base_pitch,base_roll\n0,0,0\n")
        (tmp_path / f"{run}_camera.csv").write_text(
            "wall_time_s,target_visible,bbox_scale,u_err,v_err,preview_term_v\n"
            f"0,1,0.1,0,{error},0.01\n"
        )
    result = compare_sign_sweep(tmp_path)
    assert result["b_pitch_positive"]["v_rms_mean"] == pytest.approx(positive)
    assert result["b_pitch_negative"]["v_rms_mean"] == pytest.approx(negative)
    assert expected in result["recommendation"]
