from unittest.mock import Mock, patch

from policy.scripted.skill_hole import HoleRun, TrayStandRun


def test_close_up_can_only_refine_to_an_unoccupied_larger_bore():
    policy = Mock()
    policy.done_goals = [{"seat": "bore_m30"}]
    bolt = {"length": 0.12, "width": 0.045, "hole": 0.0}
    run = HoleRun(policy, {"part": bolt, "seat": "bore_m24", "refine_bore": True})

    run._refine_bore(bolt)
    assert run.bore == "bore_m24"
    policy.done_goals.clear()
    run._refine_bore(bolt)
    assert run.bore == "bore_m30"
    assert run.refined_bore == "bore_m30"


def test_refined_bore_rejects_raw_grip_outside_head_band():
    bolt = {"length": 0.12, "width": 0.045, "hole": 0.0}
    policy = Mock(done_goals=[])
    run = HoleRun(policy, {"part": bolt, "seat": "bore_m24", "refine_bore": True})
    run._refine_bore(bolt)
    run.info = {"bore": "bore_m30", "probes": 0}
    with patch.object(run, "_release_and_survey") as release:
        run._check(None, None, 0.44)
    release.assert_called_once_with("grip does not confirm the close-up size")


def test_laydown_reacquisition_ignores_stationary_parts_and_requires_unique_fragment():
    policy = Mock(fixture=(0.55, 0, 0))
    moved = {"xy": (0.58, -0.30), "length": 0.030, "width": 0.016, "hole": 0.0}
    decoy = {"xy": (0.65, -0.32), "length": 0.065, "width": 0.026, "hole": 0.0}
    run = HoleRun(policy, {"part": moved, "seat": "bore_m16", "reacquire": True, "stationary": [decoy["xy"]]})
    run.lay_xy = moved["xy"]

    assert run._lay_candidates([decoy, moved], 0.12) == [moved]
    assert run._lay_candidates([decoy], 0.12) == []
    assert run._lay_candidates([moved, {**moved, "xy": (0.56, -0.29)}], 0.12) == []


def test_bore_laydown_picks_full_size_match_but_standing_tray_can_use_fragments():
    policy = Mock(fixture=(0.55, 0, 0))
    fragment = {"xy": (0.58, -0.30), "length": 0.023, "width": 0.021, "hole": 0.0}
    bolt = {**fragment, "xy": (0.66, -0.30), "length": 0.053}
    closer = {**bolt, "xy": (0.60, -0.30), "length": 0.046}
    decoy = {**bolt, "xy": (0.62, -0.30), "length": 0.085}
    goal = {"part": bolt, "seat": "bore_m16", "size": 16}
    bore = HoleRun(policy, goal)
    tray = TrayStandRun(policy, {**goal, "seat": "tray", "pose": "standing"})
    bore.lay_xy = tray.lay_xy = fragment["xy"]

    assert bore._find_laid_bolt([fragment, bolt, decoy], close=True) == (bolt, 1)
    assert bore._find_laid_bolt([bolt, closer, decoy], close=False) == (closer, 2)
    assert bore._find_laid_bolt([fragment, decoy], close=False) == (None, 0)
    assert tray._find_laid_bolt([fragment], close=True) == (fragment, 1)
